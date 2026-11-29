from dataclasses import asdict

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
                     chat_service=FakeChat(ChatResponse("Answer [1]", [reference])), documents=document_store)
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    search = client.post("/search", json={"query": "evidence"})
    assert search.status_code == 200 and search.json()["results"][0]["score"] == 0.9
    chat = client.post("/chat", json={"question": "question"})
    assert chat.status_code == 200 and chat.json()["answer"] == "Answer [1]"
    assert client.get("/documents").json()["documents"][0]["doc_id"] == "doc"
    assert client.get("/documents/doc").json()["source_name"] == "source.pdf"
    assert client.get("/documents/missing").status_code == 404


def test_api_validates_request_and_catches_service_failure(tmp_path):
    class Broken:
        def search(self, *args, **kwargs):
            raise RuntimeError("index unavailable")
    client = TestClient(create_app(search_service=Broken(), documents=LocalDocumentStore(tmp_path / "docs.sqlite3")))
    assert client.post("/search", json={"query": ""}).status_code == 422
    assert client.post("/search", json={"query": "valid"}).status_code == 503
