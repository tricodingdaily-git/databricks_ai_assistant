from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


class TextEmbedder(Protocol):
    model_version: str

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = MODEL_NAME, batch_size: int = 32, revision: str = "main") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name, device="cpu", revision=revision)
        first_module = getattr(self._model, "_first_module", lambda: None)()
        config = getattr(getattr(first_module, "auto_model", None), "config", None)
        resolved_revision = getattr(config, "_commit_hash", None)
        if not resolved_revision:
            try:
                from huggingface_hub import try_to_load_from_cache

                cached_config = try_to_load_from_cache(model_name, "config.json", revision=revision)
                if isinstance(cached_config, (str, Path)):
                    candidate = Path(cached_config)
                    resolved_revision = candidate.parent.name if candidate.parent.parent.name == "snapshots" else None
            except (OSError, ValueError):
                resolved_revision = None
        if not resolved_revision and not (len(revision) == 40 and all(char in "0123456789abcdef" for char in revision.casefold())):
            raise ValueError("Embedding model revision must resolve to an immutable 40-character commit hash")
        self.model_version = f"{model_name}@{resolved_revision or revision}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
        vectors = self._model.encode(
            list(texts), batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape != (len(texts), EMBEDDING_DIMENSION):
            raise ValueError(f"Expected ({len(texts)}, {EMBEDDING_DIMENSION}) embeddings, got {vectors.shape}")
        return vectors


class EmbeddingCache:
    """SQLite cache keyed by chunk ID, content hash, and model version."""

    def __init__(self, path: str | Path, dimension: int = EMBEDDING_DIMENSION) -> None:
        self.path = Path(path)
        self.dimension = dimension
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS embeddings (
                chunk_id TEXT NOT NULL, content_hash TEXT NOT NULL, model_version TEXT NOT NULL,
                dimension INTEGER NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(chunk_id, content_hash, model_version))""")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def get_or_create(self, chunks, embedder: TextEmbedder) -> np.ndarray:
        result = np.zeros((len(chunks), self.dimension), dtype=np.float32)
        missing: list[tuple[int, object, str]] = []
        with self._connect() as conn:
            for i, chunk in enumerate(chunks):
                digest = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
                row = conn.execute("SELECT dimension, vector FROM embeddings WHERE chunk_id=? AND content_hash=? AND model_version=?",
                                   (chunk.chunk_id, digest, embedder.model_version)).fetchone()
                if row:
                    dim, blob = row
                    if dim != self.dimension:
                        raise ValueError(f"Cached embedding dimension mismatch for {chunk.chunk_id}")
                    result[i] = np.frombuffer(blob, dtype=np.float32, count=self.dimension)
                else:
                    missing.append((i, chunk, digest))
            if missing:
                vectors = np.asarray(embedder.encode([chunk.text for _, chunk, _ in missing]), dtype=np.float32)
                if vectors.shape != (len(missing), self.dimension):
                    raise ValueError(f"Embedder returned unexpected shape {vectors.shape}")
                norms = np.linalg.norm(vectors, axis=1)
                if not np.allclose(norms, 1.0, atol=1e-3):
                    raise ValueError("Embedder must return normalized vectors")
                for (i, chunk, digest), vector in zip(missing, vectors, strict=True):
                    result[i] = vector
                    conn.execute("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?, ?)",
                                 (chunk.chunk_id, digest, embedder.model_version, self.dimension, vector.tobytes()))
        return result
