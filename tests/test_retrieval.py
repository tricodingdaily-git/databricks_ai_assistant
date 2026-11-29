import numpy as np

from embedding.local import EmbeddingCache
from retrieval.faiss_store import FaissVectorStore
from retrieval.hybrid import HybridRetriever, keyword_search


def test_faiss_semantic_search_and_category_filter(sample_chunks, embedder):
    vectors = embedder.encode([chunk.text for chunk in sample_chunks])
    store = FaissVectorStore(sample_chunks, vectors)
    results = store.search("lakehouse water", embedder, top_k=3)
    assert results and "Lakehouse" in results[0].text
    assert all(result.score <= 1.001 for result in results)
    assert store.search("lakehouse", embedder, category="missing") == []


def test_faiss_index_persists_metadata(tmp_path, sample_chunks, embedder):
    store = FaissVectorStore(sample_chunks, embedder.encode([chunk.text for chunk in sample_chunks]))
    store.save(tmp_path)
    loaded = FaissVectorStore.load(tmp_path)
    assert len(loaded.chunks) == len(sample_chunks)
    result = loaded.search("quarterly revenue", embedder, top_k=1)[0]
    assert "Revenue" in result.text


def test_keyword_and_hybrid_search(sample_chunks, embedder):
    keyword = keyword_search("quarterly revenue", sample_chunks, top_k=2)
    assert keyword and "Revenue" in keyword[0].text
    store = FaissVectorStore(sample_chunks, embedder.encode([chunk.text for chunk in sample_chunks]))
    hybrid = HybridRetriever(store, embedder).search("quarterly revenue", top_k=2)
    assert hybrid
    assert hybrid[0].chunk_id == keyword[0].chunk_id


def test_duplicate_document_and_chunks_are_idempotent(tmp_path, sample_document, sample_chunks):
    from retrieval.catalog import LocalDocumentStore

    store = LocalDocumentStore(tmp_path / "docs.sqlite3")
    store.upsert(sample_document, sample_chunks)
    store.upsert(sample_document, sample_chunks)
    assert len(store.list_documents()) == 1
    assert len(store.all_chunks()) == len(sample_chunks)
