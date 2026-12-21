from __future__ import annotations

import json
import hashlib
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

from embedding.local import EMBEDDING_DIMENSION, TextEmbedder
from processing.chunking import TextChunk


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    doc_id: str
    text: str
    source_name: str
    source_path: str
    category: str | None
    chunk_index: int
    page_number: int | None
    score: float
    version_id: str = ""
    # Component scores for relevance gating. ``score`` is the ranking score
    # (cosine for semantic-only, RRF for hybrid); these carry the raw
    # semantic cosine / lexical overlap when known.
    semantic_score: float | None = None
    lexical_score: float | None = None


class FaissVectorStore:
    """Cosine similarity over normalized vectors via FAISS inner product."""

    def __init__(self, chunks: list[TextChunk] | None = None, vectors: np.ndarray | None = None,
                 dimension: int = EMBEDDING_DIMENSION, *, model_version: str | None = None) -> None:
        self.dimension = dimension
        self.model_version = model_version
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[TextChunk] = []
        if chunks is not None and vectors is not None:
            self.rebuild(chunks, vectors, model_version=model_version)

    def rebuild(self, chunks: list[TextChunk], vectors: np.ndarray, *, model_version: str | None = None) -> None:
        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError("FAISS index cannot contain duplicate chunk IDs")
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape != (len(chunks), self.dimension):
            raise ValueError(f"Expected ({len(chunks)}, {self.dimension}) vectors, got {vectors.shape}")
        if len(vectors) and not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
            raise ValueError("FAISS cosine index requires normalized vectors")
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(np.ascontiguousarray(vectors))
        self.chunks = list(chunks)
        self.model_version = model_version

    def search(self, query: str, embedder: TextEmbedder, *, top_k: int = 5,
               category: str | None = None) -> list[SearchResult]:
        if not self.chunks or top_k <= 0:
            return []
        if self.model_version is None:
            raise ValueError("FAISS index has no embedding model manifest; rebuild it before searching")
        if embedder.model_version != self.model_version:
            raise ValueError(
                f"FAISS model version mismatch: index={self.model_version!r}, query={embedder.model_version!r}")
        query_vector = np.asarray(embedder.encode([query]), dtype=np.float32)
        if query_vector.shape != (1, self.dimension):
            raise ValueError(f"Query embedding must have shape (1, {self.dimension})")
        if not np.allclose(np.linalg.norm(query_vector, axis=1), 1.0, atol=1e-3):
            raise ValueError("Query embedding must be normalized")
        scores, ids = self.index.search(query_vector, len(self.chunks))
        results = []
        for score, idx in zip(scores[0], ids[0], strict=True):
            chunk = self.chunks[int(idx)]
            if category is not None and chunk.category != category:
                continue
            results.append(SearchResult(**asdict(chunk), score=float(score), semantic_score=float(score)))
            if len(results) >= top_k:
                break
        return results

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        generations = directory / "generations"
        generations.mkdir(parents=True, exist_ok=True)
        generation_id = uuid.uuid4().hex
        staging = Path(tempfile.mkdtemp(prefix=".index-", dir=generations))
        final = generations / generation_id
        chunks_payload = json.dumps([asdict(chunk) for chunk in self.chunks], ensure_ascii=False, indent=2)
        chunk_digest = hashlib.sha256("\n".join(chunk.chunk_id for chunk in self.chunks).encode()).hexdigest()
        try:
            faiss.write_index(self.index, str(staging / "chunks.faiss"))
            (staging / "chunks.json").write_text(chunks_payload, encoding="utf-8")
            index_digest = hashlib.sha256((staging / "chunks.faiss").read_bytes()).hexdigest()
            (staging / "metadata.json").write_text(json.dumps({
                "model_version": self.model_version,
                "dimension": self.dimension,
                "count": len(self.chunks),
                "chunk_id_sha256": chunk_digest,
                "index_sha256": index_digest,
            }, indent=2), encoding="utf-8")
            os.replace(staging, final)
            pointer_tmp = directory / f".active-{generation_id}.tmp"
            pointer_tmp.write_text(json.dumps({"generation": generation_id}), encoding="utf-8")
            os.replace(pointer_tmp, directory / "active_index.json")
        finally:
            if staging.exists():
                # Only this unique staging directory is removed on a failed save.
                import shutil
                shutil.rmtree(staging)

    @classmethod
    def load(cls, directory: str | Path, dimension: int = EMBEDDING_DIMENSION,
             *, expected_model_version: str | None = None) -> "FaissVectorStore":
        directory = Path(directory)
        pointer = directory / "active_index.json"
        if pointer.exists():
            generation_id = json.loads(pointer.read_text(encoding="utf-8"))["generation"]
            if not isinstance(generation_id, str) or not re.fullmatch(r"[0-9a-f]{32}", generation_id):
                raise ValueError("Invalid FAISS active generation pointer")
            directory = directory / "generations" / generation_id
        store = cls(dimension=dimension)
        store.index = faiss.read_index(str(directory / "chunks.faiss"))
        store.chunks = [TextChunk(**item) for item in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))]
        if store.index.ntotal != len(store.chunks) or store.index.d != dimension:
            raise ValueError("FAISS index and chunk metadata counts do not match")
        if len({chunk.chunk_id for chunk in store.chunks}) != len(store.chunks):
            raise ValueError("FAISS chunk metadata contains duplicate chunk IDs")
        metadata_path = directory / "metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            store.model_version = metadata.get("model_version")
            chunk_digest = hashlib.sha256("\n".join(chunk.chunk_id for chunk in store.chunks).encode()).hexdigest()
            index_digest = hashlib.sha256((directory / "chunks.faiss").read_bytes()).hexdigest()
            if metadata.get("dimension") != dimension or metadata.get("count") != len(store.chunks) \
                    or metadata.get("chunk_id_sha256") != chunk_digest \
                    or metadata.get("index_sha256") != index_digest:
                raise ValueError("FAISS index manifest does not match its vectors and chunk metadata")
        if expected_model_version is not None and store.model_version != expected_model_version:
            raise ValueError(
                f"FAISS model version mismatch: index={store.model_version!r}, expected={expected_model_version!r}")
        return store

    @classmethod
    def activate_generation(cls, directory: str | Path, generation_id: str,
                            *, expected_model_version: str | None = None) -> None:
        """Atomically switch to a validated retained index generation for rollback."""
        if not re.fullmatch(r"[0-9a-f]{32}", generation_id):
            raise ValueError("Invalid FAISS generation ID")
        directory = Path(directory)
        generation_path = directory / "generations" / generation_id
        cls.load(generation_path, expected_model_version=expected_model_version)
        pointer_tmp = directory / f".active-{uuid.uuid4().hex}.tmp"
        pointer_tmp.write_text(json.dumps({"generation": generation_id}), encoding="utf-8")
        os.replace(pointer_tmp, directory / "active_index.json")
