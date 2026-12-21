"""Capped session-only upload for the public demo."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from demo import DeterministicHashingEmbedder, build_demo_service
from demo.synthetic import SYNTHETIC_DOCUMENTS, SyntheticDocument, render_pdf
from demo.upload import (
    MAX_UPLOAD_BYTES,
    DemoUploadError,
    process_upload,
    sanitise_filename,
)
from rag.service import NO_EVIDENCE

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "streamlit_app_upload", ROOT / "app" / "streamlit_app.py")
streamlit_app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(streamlit_app)

CUSTOM = SyntheticDocument(
    filename="ignore-me.pdf", category="Custom", title="Zebra Logistics Handbook",
    pages=(("Zebra Logistics handbook. Refund policy: zebra customers receive "
           "a full refund within 45 days of delivery when the parcel arrives "
           "damaged. Support tickets are answered within two business days."),))


@pytest.fixture(scope="module")
def demo_service():
    return build_demo_service(DeterministicHashingEmbedder())


def test_upload_search_citation_and_scopes(demo_service):
    backend = streamlit_app.PublicDemoBackend(service=demo_service)
    combined, uploaded_only, meta = backend.upload(
        render_pdf(CUSTOM), "../../My Handbook!!.PDF")
    assert meta["source_name"] == "My-Handbook.pdf"
    assert meta["uploaded"] is True and meta["synthetic"] is False
    assert len(combined.documents()) == 4
    assert len(uploaded_only.documents()) == 1
    # Shared synthetic service untouched (no cross-session leakage).
    assert len(demo_service.documents()) == 3

    payload = uploaded_only.chat(
        "Within how many days do zebra customers receive a full refund?",
        top_k=3, category=None)
    assert "45 days" in payload["answer"]
    assert "[1]" in payload["answer"]
    assert payload["references"][0]["source_name"] == "My-Handbook.pdf"
    assert payload["references"][0]["page_number"] == 1

    # Synthetic question still works combined, not in uploaded-only scope.
    assert "24 days" in combined.chat(
        "How many days of paid annual leave do employees receive?",
        top_k=3, category=None)["answer"]
    assert uploaded_only.chat(
        "How many days of paid annual leave do employees receive?",
        top_k=3, category=None)["answer"] == NO_EVIDENCE


def test_upload_caps_and_validation():
    embedder = DeterministicHashingEmbedder()
    good = render_pdf(CUSTOM)
    with pytest.raises(DemoUploadError, match="too large"):
        process_upload(b"%PDF-" + b"x" * MAX_UPLOAD_BYTES, "big.pdf", embedder)
    with pytest.raises(DemoUploadError, match="Only PDF"):
        process_upload(b"not a pdf at all", "notes.txt", embedder)
    with pytest.raises(DemoUploadError, match="Only PDF"):
        process_upload(b"plain text renamed", "fake.pdf", embedder)
    with pytest.raises(DemoUploadError, match="empty"):
        process_upload(b"", "empty.pdf", embedder)
    with pytest.raises(DemoUploadError, match="truncated|Could not read"):
        process_upload(good[: len(good) // 2], "cut.pdf", embedder)

    many_pages = SyntheticDocument(
        filename="many.pdf", category="X", title="Many",
        pages=tuple(f"Page {i} has enough text about zebra refunds and delivery."
                    for i in range(21)))
    with pytest.raises(DemoUploadError, match="20 pages"):
        process_upload(render_pdf(many_pages), "many.pdf", embedder)

    blank = SyntheticDocument(filename="blank.pdf", category="X",
                              title=" ", pages=(" ",))
    with pytest.raises(DemoUploadError, match="No extractable text"):
        process_upload(render_pdf(blank), "blank.pdf", embedder)


def test_sanitise_filename():
    assert sanitise_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitise_filename("..\\..\\evil name.pdf") == "evil-name.pdf"
    assert sanitise_filename(None) == "uploaded.pdf"
    assert sanitise_filename("résumé.pdf").endswith(".pdf")


def test_upload_writes_nothing_to_disk(tmp_path, monkeypatch, demo_service):
    monkeypatch.chdir(tmp_path)
    backend = streamlit_app.PublicDemoBackend(service=demo_service)
    backend.upload(render_pdf(SYNTHETIC_DOCUMENTS[0]), "hr-copy.pdf")
    assert list(tmp_path.rglob("*")) == []
