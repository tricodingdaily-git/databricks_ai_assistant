import sys
import types

import numpy as np
import pytest

from embedding.local import EMBEDDING_DIMENSION, EmbeddingCache, SentenceTransformerEmbedder
from processing.chunking import TextChunk


def test_cache_generates_normalized_384d_vectors_once(tmp_path, sample_chunks, embedder):
    cache = EmbeddingCache(tmp_path / "cache.sqlite3")
    first = cache.get_or_create(sample_chunks, embedder)
    assert first.shape == (len(sample_chunks), 384)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)
    assert embedder.calls == 1
    second = cache.get_or_create(sample_chunks, embedder)
    assert np.array_equal(first, second)
    assert embedder.calls == 1


def test_cache_reembeds_changed_content_and_model(tmp_path, embedder):
    cache = EmbeddingCache(tmp_path / "cache.sqlite3")
    chunk = TextChunk("same-id", "doc", "lake data", "x.pdf", "/x.pdf", None, 0, 1)
    cache.get_or_create([chunk], embedder)
    changed = TextChunk("same-id", "doc", "finance data", "x.pdf", "/x.pdf", None, 0, 1)
    cache.get_or_create([changed], embedder)
    assert embedder.calls == 2


def test_cache_keeps_distinct_embedding_versions(tmp_path, embedder):
    cache = EmbeddingCache(tmp_path / "models.sqlite3")
    chunk = TextChunk("chunk-v1", "doc", "lake data", "x.pdf", "x.pdf", None, 0, 1)
    first = cache.get_or_create([chunk], embedder)
    embedder.model_version = "fake-384-v2"
    second = cache.get_or_create([chunk], embedder)
    assert first.shape == second.shape == (1, 384)
    assert embedder.calls == 2
    embedder.model_version = "fake-384-v1"
    cache.get_or_create([chunk], embedder)
    assert embedder.calls == 2


def test_sentence_transformer_uses_cpu_and_normalization(monkeypatch):
    observed = {}

    class FakeModel:
        def _first_module(self):
            from types import SimpleNamespace
            return SimpleNamespace(auto_model=SimpleNamespace(
                config=SimpleNamespace(_commit_hash="a" * 40)))

        def encode(self, texts, **kwargs):
            observed.update(kwargs)
            vectors = np.ones((len(texts), EMBEDDING_DIMENSION), dtype=np.float32)
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(
        SentenceTransformer=lambda name, device, revision: observed.update({"name": name, "device": device, "revision": revision}) or FakeModel()))
    model = SentenceTransformerEmbedder(batch_size=4)
    vectors = model.encode(["hello"])
    assert observed["device"] == "cpu"
    assert observed["revision"] == "main"
    assert observed["normalize_embeddings"] is True
    assert vectors.shape == (1, 384)
    assert np.isclose(np.linalg.norm(vectors[0]), 1)
    assert model.model_version.endswith("@" + "a" * 40)


def test_sentence_transformer_rejects_unresolved_mutable_model_revision(monkeypatch):
    class UnpinnedModel:
        def _first_module(self):
            from types import SimpleNamespace
            return SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace()))

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(
        SentenceTransformer=lambda *_args, **_kwargs: UnpinnedModel()))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(
        try_to_load_from_cache=lambda *_args, **_kwargs: None))
    with pytest.raises(ValueError, match="immutable 40-character commit hash"):
        SentenceTransformerEmbedder(revision="main")
