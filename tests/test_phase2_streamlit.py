"""Phase 2 P0: Streamlit backend shapes without importing Streamlit."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from rag.service import ChatResponse
from retrieval.faiss_store import SearchResult

APP_PATH = Path(__file__).parents[1] / "app" / "streamlit_app.py"
spec = importlib.util.spec_from_file_location("streamlit_app", APP_PATH)
streamlit_app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(streamlit_app)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self):
        self.calls = []

    def post(self, url, *, json, headers, timeout):
        self.calls.append(("POST", url, json, headers))
        if url.endswith("/chat"):
            return FakeResponse({"answer": "A [1]", "references": []})
        return FakeResponse({"results": [{"chunk_id": "c1"}]})

    def get(self, url, *, headers, timeout):
        self.calls.append(("GET", url, None, headers))
        return FakeResponse({"documents": [{"doc_id": "d1"}]})


def test_http_backend_sends_api_key_header():
    session = FakeSession()
    backend = streamlit_app.HttpBackend("http://api.example/", api_key="k", session=session)
    assert backend.chat("q", top_k=5, category=None)["answer"] == "A [1]"
    assert backend.search("q", top_k=5, category=None)[0]["chunk_id"] == "c1"
    assert backend.documents()[0]["doc_id"] == "d1"
    assert all(call[3] == {"X-API-Key": "k"} for call in session.calls)
    assert session.calls[0][1] == "http://api.example/chat"


def test_inprocess_backend_uses_service_layer_and_summaries():
    reference = SearchResult("c1", "d1", "Delta Lake text", "lake.pdf", "lake.pdf",
                             None, 0, 1, 0.9, semantic_score=0.9)
    backend = streamlit_app.InProcessBackend(
        search_service=SimpleNamespace(search=lambda q, **kw: [reference]),
        chat_service=SimpleNamespace(
            answer=lambda q, **kw: ChatResponse("Delta Lake [1]", [reference])),
        documents=SimpleNamespace(list_documents=lambda: [
            {"doc_id": "d1", "source_name": "lake.pdf", "page_texts": ["secret"]}]),
    )
    assert backend.chat("q", top_k=5, category=None)["references"][0]["chunk_id"] == "c1"
    assert backend.search("q", top_k=5, category=None)[0]["semantic_score"] == 0.9
    docs = backend.documents()
    assert docs[0]["page_count"] == 1 and "page_texts" not in docs[0]


def test_demo_mode_selection_and_ephemeral_warning(monkeypatch):
    monkeypatch.delenv("LAKEHOUSE_DEMO_MODE", raising=False)
    assert streamlit_app.demo_mode() == "http"
    monkeypatch.setenv("LAKEHOUSE_DEMO_MODE", "inprocess")
    assert streamlit_app.demo_mode() == "inprocess"
    assert "ephemeral" in streamlit_app.EPHEMERAL_WARNING
    assert "synthetic" in streamlit_app.EPHEMERAL_WARNING


def test_slim_requirements_exclude_heavy_stack():
    root = Path(__file__).parents[1]
    def packages(path):
        return "\n".join(line for line in path.read_text().casefold().splitlines()
                         if line.strip() and not line.strip().startswith("#"))

    app_reqs = packages(root / "app" / "requirements.txt")
    demo_reqs = packages(root / "requirements-demo.txt")
    for heavy in ("torch", "pyspark", "databricks", "pytest", "faiss"):
        assert heavy not in app_reqs
    for excluded in ("pyspark", "databricks-sdk", "uvicorn", "pytest"):
        assert excluded not in demo_reqs
