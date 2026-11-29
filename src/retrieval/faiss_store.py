from __future__ import annotations

import json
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


class FaissVectorStore:
    """Cosine similarity over normalized vectors via FAISS inner product."""

    def __init__(self, chunks: list[TextChunk] | None = None, vectors: np.ndarray | None = None,
                 dimension: int = EMBEDDING_DIMENSION) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[TextChunk] = []
        if chunks is not None and vectors is not None:
            self.rebuild(chunks, vectors)

    def rebuild(self, chunks: list[TextChunk], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape != (len(chunks), self.dimension):
            raise ValueError(f"Expected ({len(chunks)}, {self.dimension}) vectors, got {vectors.shape}")
        if len(vectors) and not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
            raise ValueError("FAISS cosine index requires normalized vectors")
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(np.ascontiguousarray(vectors))
        self.chunks = list(chunks)

    def search(self, query: str, embedder: TextEmbedder, *, top_k: int = 5,
               category: str | None = None) -> list[SearchResult]:
        if not self.chunks or top_k <= 0:
            return []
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
            results.append(SearchResult(**asdict(chunk), score=float(score)))
            if len(results) >= top_k:
                break
        return results

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "chunks.faiss"))
        (directory / "chunks.json").write_text(
            json.dumps([asdict(chunk) for chunk in self.chunks], ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, dimension: int = EMBEDDING_DIMENSION) -> "FaissVectorStore":
        directory = Path(directory)
        store = cls(dimension=dimension)
        store.index = faiss.read_index(str(directory / "chunks.faiss"))
        store.chunks = [TextChunk(**item) for item in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))]
        if store.index.ntotal != len(store.chunks):
            raise ValueError("FAISS index and chunk metadata counts do not match")
        return store
