from dataclasses import asdict
from types import SimpleNamespace

from fastapi.testclient import TestClient

from api.main import create_app
from ingestion.pdf import ExtractedDocument
from rag.service import ChatResponse
from retrieval.catalog import LocalDocumentStore
from retrieval.faiss_store import SearchResult
from processing.chunking import chunk_document


class FakeSearch:
    def __init__(self, result):
        self.result = result

    def search(self, query, *, top_k, category=None):
        return self.result[:top_k]


class FakeChat:
    def __init__(self, result):
        self.result = result

    def answer(self, question, *, top_k, category=None):
        return self.result


def test_api_health_search_chat_and_documents(tmp_path):
    reference = SearchResult("chunk", "doc", "Grounded evidence", "source.pdf", "/source.pdf", None, 0, 1, 0.9)
    doc = ExtractedDocument("doc", "source.pdf", "/source.pdf", "sha", ("Grounded evidence",))
    document_store = LocalDocumentStore(tmp_path / "docs.sqlite3")
    document_store.upsert(doc, chunk_document(doc, chunk_size=100, overlap=10))
    app = create_app(search_service=FakeSearch([reference]),
                     chat_service=FakeChat(ChatResponse("Answer [1]", [reference])),
                     documents=document_store, api_key="test-key")
    client = TestClient(app, headers={"X-API-Key": "test-key"})
    assert client.get("/health").json()["status"] == "ok"
    search = client.post("/search", json={"query": "evidence"})
    assert search.status_code == 200 and search.json()["results"][0]["score"] == 0.9
    chat = client.post("/chat", json={"question": "question"})
    assert chat.status_code == 200 and chat.json()["answer"] == "Answer [1]"
    listed = client.get("/documents").json()["documents"][0]
    assert listed["doc_id"] == "doc" and "page_texts" not in listed
    detail = client.get("/documents/doc").json()
    assert detail["source_name"] == "source.pdf" and "page_texts" not in detail
    assert client.get("/documents/missing").status_code == 404


def test_api_validates_request_and_catches_service_failure(tmp_path):
    class Broken:
        def search(self, *args, **kwargs):
            raise RuntimeError("index unavailable")
    client = TestClient(create_app(search_service=Broken(), api_key="test-key",
                                   documents=LocalDocumentStore(tmp_path / "docs.sqlite3")),
                        headers={"X-API-Key": "test-key"})
    assert client.post("/search", json={"query": ""}).status_code == 422
    assert client.post("/search", json={"query": "valid"}).status_code == 503


def test_api_rebuilds_faiss_when_model_revision_changes(tmp_path, monkeypatch, sample_document, sample_chunks, embedder):
    import api.main as api_main
    from retrieval.faiss_store import FaissVectorStore

    generated = tmp_path / "generated"
    index_dir = generated / "faiss"
    store = LocalDocumentStore(generated / "documents.sqlite3")
    store.upsert(sample_document, sample_chunks)
    embedder.model_version = "old-revision"
    old_index = FaissVectorStore(sample_chunks, embedder.encode([chunk.text for chunk in sample_chunks]),
                                 model_version=embedder.model_version)
    old_index.save(index_dir)
    old_generation = __import__("json").loads((index_dir / "active_index.json").read_text())["generation"]

    embedder.model_version = "new-revision"
    monkeypatch.setattr(api_main, "settings", SimpleNamespace(
        vector_index_dir=index_dir, generated_dir=generated, embedding_cache=generated / "cache.sqlite3",
        model_name="fake", batch_size=2, model_revision="pin"))
    monkeypatch.setattr(api_main, "SentenceTransformerEmbedder", lambda *_args, **_kwargs: embedder)
    monkeypatch.setattr(api_main, "EmbeddingCache", lambda _path: SimpleNamespace(
        get_or_create=lambda chunks, model: model.encode([chunk.text for chunk in chunks])))

    retriever = api_main.DefaultSearchService()._get()
    assert retriever.store.model_version == "new-revision"
    assert (index_dir / "generations" / old_generation / "chunks.faiss").is_file()
    assert FaissVectorStore.load(index_dir).model_version == "new-revision"
