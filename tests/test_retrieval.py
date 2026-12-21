import numpy as np

from embedding.local import EmbeddingCache
from retrieval.faiss_store import FaissVectorStore
from retrieval.hybrid import HybridRetriever, keyword_search


def test_faiss_semantic_search_and_category_filter(sample_chunks, embedder):
    vectors = embedder.encode([chunk.text for chunk in sample_chunks])
    store = FaissVectorStore(sample_chunks, vectors, model_version=embedder.model_version)
    results = store.search("lakehouse water", embedder, top_k=3)
    assert results and "Lakehouse" in results[0].text
    assert all(result.score <= 1.001 for result in results)
    assert store.search("lakehouse", embedder, category="missing") == []


def test_faiss_index_persists_metadata(tmp_path, sample_chunks, embedder):
    store = FaissVectorStore(sample_chunks, embedder.encode([chunk.text for chunk in sample_chunks]),
                             model_version=embedder.model_version)
    store.save(tmp_path)
    loaded = FaissVectorStore.load(tmp_path)
    assert len(loaded.chunks) == len(sample_chunks)
    result = loaded.search("quarterly revenue", embedder, top_k=1)[0]
    assert "Revenue" in result.text


def test_keyword_and_hybrid_search(sample_chunks, embedder):
    keyword = keyword_search("quarterly revenue", sample_chunks, top_k=2)
    assert keyword and "Revenue" in keyword[0].text
    store = FaissVectorStore(sample_chunks, embedder.encode([chunk.text for chunk in sample_chunks]),
                             model_version=embedder.model_version)
    hybrid = HybridRetriever(store, embedder).search("quarterly revenue", top_k=2)
    assert hybrid
    assert hybrid[0].chunk_id == keyword[0].chunk_id


def test_faiss_index_binds_model_revision_and_rejects_mismatch(tmp_path, sample_chunks, embedder):
    vectors = embedder.encode([chunk.text for chunk in sample_chunks])
    store = FaissVectorStore(sample_chunks, vectors, model_version=embedder.model_version)
    store.save(tmp_path)
    loaded = FaissVectorStore.load(tmp_path, expected_model_version=embedder.model_version)
    assert loaded.model_version == embedder.model_version
    embedder.model_version = "different-model-revision"
    import pytest
    with pytest.raises(ValueError, match="FAISS model version mismatch"):
        loaded.search("lakehouse", embedder)


def test_faiss_save_keeps_previous_generation_for_rollback(tmp_path, sample_chunks, embedder):
    first = FaissVectorStore(sample_chunks, embedder.encode([chunk.text for chunk in sample_chunks]),
                             model_version=embedder.model_version)
    first.save(tmp_path)
    old_generation = __import__("json").loads((tmp_path / "active_index.json").read_text())["generation"]
    changed = FaissVectorStore(sample_chunks[:-1], embedder.encode([c.text for c in sample_chunks[:-1]]),
                               model_version=embedder.model_version)
    changed.save(tmp_path)
    assert (tmp_path / "generations" / old_generation / "chunks.faiss").is_file()
    assert len(FaissVectorStore.load(tmp_path).chunks) == len(sample_chunks) - 1
    FaissVectorStore.activate_generation(tmp_path, old_generation,
                                        expected_model_version=embedder.model_version)
    assert len(FaissVectorStore.load(tmp_path).chunks) == len(sample_chunks)


def test_duplicate_document_and_chunks_are_idempotent(tmp_path, sample_document, sample_chunks):
    from retrieval.catalog import LocalDocumentStore

    store = LocalDocumentStore(tmp_path / "docs.sqlite3")
    store.upsert(sample_document, sample_chunks)
    store.upsert(sample_document, sample_chunks)
    assert len(store.list_documents()) == 1
    assert len(store.all_chunks()) == len(sample_chunks)
    assert len(store.list_documents(current_only=False)) == 1


def test_document_version_history_and_current_retrieval(tmp_path, sample_document, sample_chunks):
    from dataclasses import replace

    from retrieval.catalog import LocalDocumentStore
    from processing.chunking import chunk_document

    store = LocalDocumentStore(tmp_path / "versions.sqlite3")
    store.upsert(sample_document, sample_chunks)
    old_chunks = store.all_chunks()
    changed = replace(sample_document, content_sha256="changed-hash", version_id="version-2",
                      page_texts=("Changed current contents for retrieval.",))
    new_chunks = chunk_document(changed, chunk_size=100, overlap=0)
    store.upsert(changed, new_chunks)

    assert [doc["version_id"] for doc in store.list_documents()] == ["version-2"]
    history = store.list_documents(current_only=False)
    assert len(history) == 2
    assert {doc["is_current"] for doc in history} == {False, True}
    assert {chunk.chunk_id for chunk in store.all_chunks()} == {chunk.chunk_id for chunk in new_chunks}
    assert {chunk.chunk_id for chunk in store.all_chunks(current_only=False)} == (
        {chunk.chunk_id for chunk in old_chunks} | {chunk.chunk_id for chunk in new_chunks})
    store.upsert(changed, new_chunks)
    assert len(store.list_documents(current_only=False)) == 2
    store.upsert(sample_document, sample_chunks)  # reverting to a retained version reactivates it
    assert store.list_documents()[0]["content_sha256"] == sample_document.content_sha256
    assert {chunk.chunk_id for chunk in store.all_chunks()} == {chunk.chunk_id for chunk in old_chunks}


def test_document_store_rejects_chunks_from_another_document(tmp_path, sample_document, sample_chunks):
    from dataclasses import replace

    import pytest

    from retrieval.catalog import LocalDocumentStore

    store = LocalDocumentStore(tmp_path / "referential.sqlite3")
    with pytest.raises(ValueError, match="must reference the document"):
        store.upsert(sample_document, [replace(sample_chunks[0], doc_id="other-doc")])


def test_pre_version_sqlite_rows_remain_retrievable(tmp_path):
    import json
    import sqlite3

    from retrieval.catalog import LocalDocumentStore

    path = tmp_path / "legacy.sqlite3"
    chunk = {"chunk_id": "old-chunk", "doc_id": "old-doc", "text": "legacy text",
             "source_name": "legacy.pdf", "source_path": "legacy.pdf", "category": None,
             "chunk_index": 0, "page_number": 1}
    document = {"doc_id": "old-doc", "source_name": "legacy.pdf", "source_path": "legacy.pdf",
                "content_sha256": "old-hash", "page_texts": ["legacy text"], "category": None}
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        connection.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, payload TEXT NOT NULL)")
        connection.execute("INSERT INTO documents VALUES (?, ?)", ("old-doc", json.dumps(document)))
        connection.execute("INSERT INTO chunks VALUES (?, ?, ?)", ("old-chunk", "old-doc", json.dumps(chunk)))

    store = LocalDocumentStore(path)
    assert store.list_documents()[0]["doc_id"] == "old-doc"
    assert store.all_chunks()[0].chunk_id == "old-chunk"


def test_legacy_sqlite_migration_rewrites_absolute_path_to_logical_identity(tmp_path, monkeypatch):
    import hashlib
    import json
    import sqlite3

    from retrieval.catalog import LocalDocumentStore

    root = tmp_path / "source"
    root.mkdir()
    pdf = root / "legacy.pdf"
    raw = b"%PDF-1.4\n%%EOF"
    pdf.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()

    class Page:
        def extract_text(self):
            return "Legacy extracted text."

    class Reader:
        is_encrypted = False
        pages = [Page()]

        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr("ingestion.pdf.PdfReader", Reader)
    path = tmp_path / "legacy.sqlite3"
    legacy_doc_id = digest
    document = {"doc_id": legacy_doc_id, "source_name": "legacy.pdf", "source_path": str(pdf),
                "content_sha256": digest, "page_texts": ["Legacy extracted text."], "category": None}
    chunk = {"chunk_id": "old-chunk-id", "doc_id": legacy_doc_id, "text": "Legacy extracted text.",
             "source_name": "legacy.pdf", "source_path": str(pdf), "category": None,
             "chunk_index": 0, "page_number": 1}
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        connection.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, payload TEXT NOT NULL)")
        connection.execute("INSERT INTO documents VALUES (?, ?)", (legacy_doc_id, json.dumps(document)))
        connection.execute("INSERT INTO chunks VALUES (?, ?, ?)",
                           ("old-chunk-id", legacy_doc_id, json.dumps(chunk)))

    store = LocalDocumentStore(path)
    assert store.migrate_legacy(root, namespace="portfolio") == 1
    current_doc = store.list_documents()[0]
    current_chunk = store.all_chunks()[0]
    assert current_doc["source_path"] == "portfolio/legacy.pdf"
    assert current_doc["doc_id"] != legacy_doc_id
    assert current_chunk.source_path == "portfolio/legacy.pdf"
    assert current_chunk.version_id == current_doc["version_id"]
    assert len(store.all_chunks(current_only=False)) == 2
    assert store.migrate_legacy(root, namespace="portfolio") == 0


def test_export_refuses_unmigrated_absolute_legacy_paths(tmp_path, monkeypatch):
    import json
    import sqlite3
    from types import SimpleNamespace

    import pytest

    import scripts.export_databricks as exporter

    source = tmp_path / "old.pdf"
    chunk = {"chunk_id": "legacy-chunk", "doc_id": "legacy-doc", "text": "legacy",
             "source_name": "old.pdf", "source_path": str(source), "category": None,
             "chunk_index": 0, "page_number": 1}
    document = {"doc_id": "legacy-doc", "source_name": "old.pdf", "source_path": str(source),
                "content_sha256": "a" * 64, "page_texts": ["legacy"], "category": None}
    database = tmp_path / "generated" / "documents.sqlite3"
    database.parent.mkdir()
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        connection.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, payload TEXT NOT NULL)")
        connection.execute("INSERT INTO documents VALUES (?, ?)", ("legacy-doc", json.dumps(document)))
        connection.execute("INSERT INTO chunks VALUES (?, ?, ?)",
                           ("legacy-chunk", "legacy-doc", json.dumps(chunk)))
    monkeypatch.setattr(exporter, "settings", SimpleNamespace(generated_dir=database.parent))
    output = tmp_path / "out.jsonl"
    with pytest.raises(ValueError, match="legacy/noncanonical chunks"):
        exporter.export_jsonl(output)
    assert not output.exists()
