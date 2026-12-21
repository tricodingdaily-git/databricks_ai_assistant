from pathlib import Path

import pytest

from ingestion.pdf import DocumentValidationError, extract_pdf
from processing.chunking import chunk_document
from scripts.ingest import canonical_source_paths, resolve_source_namespace


def test_extract_pdf_text_and_stable_document_id(tmp_path, monkeypatch):
    path = tmp_path / "guide.pdf"
    path.write_bytes(b"%PDF-1.4\n%%EOF")

    class FakePage:
        def extract_text(self):
            return "  A lakehouse document.  "

    class FakeReader:
        is_encrypted = False
        pages = [FakePage(), FakePage()]

        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr("ingestion.pdf.PdfReader", FakeReader)
    document = extract_pdf(path, category="reference")
    assert document.text == "A lakehouse document.\n\nA lakehouse document."
    assert len(document.doc_id) == 64
    assert document.category == "reference"
    again = extract_pdf(path, source_path="folder/guide.pdf", category="reference")
    moved_name = extract_pdf(path, source_path="renamed/guide.pdf", category="reference")
    assert again.doc_id != document.doc_id  # default logical path is guide.pdf
    assert again.doc_id != moved_name.doc_id
    assert again.version_id != moved_name.version_id
    assert again.source_path == "folder/guide.pdf"


def test_hybrid_identity_stable_by_normalized_logical_path(tmp_path, monkeypatch):
    path = tmp_path / "guide.pdf"
    path.write_bytes(b"%PDF-1.4\n%%EOF")

    class FakePage:
        def extract_text(self):
            return "A lakehouse document."

    class FakeReader:
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr("ingestion.pdf.PdfReader", FakeReader)
    first = extract_pdf(path, source_path="Folder\\Guide.PDF")
    same = extract_pdf(path, source_path="folder/guide.pdf")
    other_path = extract_pdf(path, source_path="other/guide.pdf")
    assert first.doc_id == same.doc_id
    assert first.content_sha256 == same.content_sha256 == other_path.content_sha256
    assert first.version_id == same.version_id
    assert other_path.doc_id != first.doc_id
    assert other_path.version_id != first.version_id
    path.write_bytes(b"%PDF-1.7\nchanged\n%%EOF")
    changed = extract_pdf(path, source_path="folder/guide.pdf")
    assert changed.doc_id == first.doc_id
    assert changed.content_sha256 != first.content_sha256
    assert changed.version_id != first.version_id


@pytest.mark.parametrize("source_path", ["../escape.pdf", "/machine/path.pdf", "C:/machine/path.pdf", ""])
def test_invalid_logical_source_paths_are_rejected(tmp_path, source_path):
    path = tmp_path / "guide.pdf"
    path.write_bytes(b"%PDF-1.4\n%%EOF")
    with pytest.raises(DocumentValidationError, match="relative path"):
        extract_pdf(path, source_path=source_path)


def test_cross_platform_paths_are_canonical_and_case_collisions_rejected():
    from ingestion.pdf import normalize_source_path

    canonical = canonical_source_paths([Path("sub\\report 1.pdf")], "finance")
    assert canonical == ["finance/sub/report 1.pdf"]
    with pytest.raises(DocumentValidationError, match="collide after normalization"):
        canonical_source_paths([Path("A.pdf"), Path("a.pdf")], "finance")
    assert canonical_source_paths([Path("report.pdf")], "finance-a") != canonical_source_paths(
        [Path("report.pdf")], "finance-b")
    assert resolve_source_namespace(Path("data/sample_documents"), "auto") == "sample_documents"
    assert resolve_source_namespace(Path("data/sample_documents"), "finance") == "finance"
    assert normalize_source_path("café/report.pdf") == normalize_source_path("cafe\u0301/report.pdf")
    assert normalize_source_path("  report.pdf") == "  report.pdf"


@pytest.mark.parametrize("path", ["folder/a:b.pdf", "folder/name. ", "folder/CON.pdf", "folder/a?.pdf"])
def test_nonportable_path_components_are_rejected(path):
    from ingestion.pdf import normalize_source_path

    with pytest.raises(DocumentValidationError, match="portable relative path"):
        normalize_source_path(path)


def test_ingest_rejects_symbolic_link_before_writing(monkeypatch, tmp_path):
    from pathlib import Path

    from scripts.ingest import ingest_directory

    (tmp_path / "linked.pdf").write_bytes(b"not read")
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "linked.pdf" or original(self))
    with pytest.raises(DocumentValidationError, match="Symbolic-link PDFs are not supported"):
        ingest_directory(tmp_path)


@pytest.mark.parametrize("name,content,error", [
    ("empty.pdf", b"", "empty"), ("notes.txt", b"x", ".pdf"), ("bad.pdf", b"not a PDF", "header"),
    ("truncated.pdf", b"%PDF-1.4\ntruncated", "EOF marker"),
])
def test_pdf_validation_rejects_invalid_inputs(tmp_path, name, content, error):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(DocumentValidationError, match=error):
        extract_pdf(path)


def test_pdf_with_no_extractable_text_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "scanned.pdf"
    path.write_bytes(b"%PDF-1.4\n%%EOF")

    class FakePage:
        def extract_text(self):
            return "  "

    class FakeReader:
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr("ingestion.pdf.PdfReader", FakeReader)
    with pytest.raises(DocumentValidationError, match="no extractable text"):
        extract_pdf(path)


def test_chunking_preserves_metadata_and_overlap(sample_document):
    chunks = chunk_document(sample_document, chunk_size=40, overlap=8)
    assert len(chunks) > 2
    assert all(chunk.doc_id == sample_document.doc_id for chunk in chunks)
    assert all(chunk.source_name == "guide.pdf" for chunk in chunks)
    assert chunks[0].page_number == 1
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    changed_version = type(sample_document)(**(sample_document.__dict__ | {"version_id": "new-version"}))
    changed_chunks = chunk_document(changed_version, chunk_size=40, overlap=8)
    assert {chunk.chunk_id for chunk in chunks}.isdisjoint({chunk.chunk_id for chunk in changed_chunks})
    assert {chunk.version_id for chunk in changed_chunks} == {"new-version"}
    assert chunk_document(sample_document, chunk_size=40, overlap=8) == chunks


def test_chunking_rejects_invalid_parameters(sample_document):
    with pytest.raises(ValueError):
        chunk_document(sample_document, chunk_size=0)
    with pytest.raises(ValueError):
        chunk_document(sample_document, chunk_size=10, overlap=10)
