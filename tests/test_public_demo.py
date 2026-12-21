"""Public synthetic demo: dataset, extractive answers, limits, packaging."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from demo import DeterministicHashingEmbedder, build_demo_service
from demo.synthetic import SAMPLE_QUESTIONS, SYNTHETIC_DOCUMENTS, write_synthetic_pdfs
from ingestion.pdf import extract_pdf
from rag.service import NO_EVIDENCE

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "streamlit_app_demo", ROOT / "app" / "streamlit_app.py")
streamlit_app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(streamlit_app)


@pytest.fixture(scope="module")
def demo_service():
    return build_demo_service(DeterministicHashingEmbedder())


def test_synthetic_pdfs_are_extractable_and_clearly_fictional(tmp_path):
    paths = write_synthetic_pdfs(tmp_path)
    assert [path.name for path in paths] == [d.filename for d in SYNTHETIC_DOCUMENTS]
    assert {d.category for d in SYNTHETIC_DOCUMENTS} == {"HR", "IT", "Finance"}
    for path, spec_doc in zip(paths, SYNTHETIC_DOCUMENTS, strict=True):
        document = extract_pdf(path, category=spec_doc.category)
        assert len(document.page_texts) == 2
        assert "synthetic" in document.text.casefold()
        assert "fictional" in document.text.casefold() or "invented" in document.text.casefold()


def test_sample_questions_answer_with_citations(demo_service):
    for question in SAMPLE_QUESTIONS:
        result = demo_service.answer(question)
        assert result.answer != NO_EVIDENCE, question
        assert "[1]" in result.answer, question
        assert result.references, question
        assert all(ref.source_name.startswith("synthetic-")
                   for ref in result.references)


def test_unrelated_question_returns_no_evidence(demo_service):
    result = demo_service.answer("How do I cook biryani at home?")
    assert result.answer == NO_EVIDENCE
    assert result.references == []


def test_demo_documents_are_summaries_only(demo_service):
    documents = demo_service.documents()
    assert len(documents) == 3
    assert all(doc["synthetic"] is True for doc in documents)
    assert all("page_texts" not in doc and "text" not in doc for doc in documents)


def test_public_backend_and_mode(monkeypatch, demo_service):
    monkeypatch.setenv("LAKEHOUSE_DEMO_MODE", "public")
    assert streamlit_app.demo_mode() == "public"
    backend = streamlit_app.PublicDemoBackend(service=demo_service)
    payload = backend.chat(SAMPLE_QUESTIONS[0], top_k=3, category=None)
    assert "24 days" in payload["answer"]
    assert payload["references"][0]["source_name"] == "synthetic-hr-policy.pdf"
    assert len(backend.documents()) == 3
    assert "synthetic" in streamlit_app.PUBLIC_DEMO_BANNER
    assert "session-only" in streamlit_app.PUBLIC_DEMO_BANNER
    assert "never upload private" in streamlit_app.PUBLIC_DEMO_BANNER


def test_demo_session_limit():
    now = 10_000.0
    assert streamlit_app.demo_request_allowed([], now=now)
    assert streamlit_app.demo_request_allowed([now - 10] * 19, now=now)
    assert not streamlit_app.demo_request_allowed([now - 10] * 20, now=now)
    assert streamlit_app.demo_request_allowed([now - 7200] * 20, now=now)


def test_demo_requirements_are_slim_and_consistent():
    def packages(path):
        return {line.strip().split(">")[0].split("=")[0].split("<")[0]
                for line in path.read_text().splitlines()
                if line.strip() and not line.strip().startswith(("#", "-"))}

    demo_reqs = packages(ROOT / "demo" / "requirements.txt")
    assert demo_reqs == packages(ROOT / "requirements-demo.txt")
    for excluded in ("pyspark", "databricks-sdk", "uvicorn", "pytest",
                     "fastapi", "openai", "faiss-cpu"):
        assert excluded not in demo_reqs
    assert {"streamlit", "sentence-transformers", "pypdf"} <= demo_reqs
    assert (ROOT / "demo" / "app.py").exists()
