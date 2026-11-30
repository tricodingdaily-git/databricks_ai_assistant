from types import SimpleNamespace

import pytest

from ingestion.pdf import DocumentValidationError, extract_pdf
from processing.chunking import chunk_document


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


@pytest.mark.parametrize("name,content,error", [
    ("empty.pdf", b"", "empty"), ("notes.txt", b"x", ".pdf"), ("bad.pdf", b"not a PDF", "header"),
    ("truncated.pdf", b"%PDF-1.4\ntruncated", "EOF marker"),
])
def test_pdf_validation_rejects_invalid_inputs(tmp_path, name, content, error):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(DocumentValidationError, match=error):
        extract_pdf(path)


def test_chunking_preserves_metadata_and_overlap(sample_document):
    chunks = chunk_document(sample_document, chunk_size=40, overlap=8)
    assert len(chunks) > 2
    assert all(chunk.doc_id == sample_document.doc_id for chunk in chunks)
    assert all(chunk.source_name == "guide.pdf" for chunk in chunks)
    assert chunks[0].page_number == 1
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_chunking_rejects_invalid_parameters(sample_document):
    with pytest.raises(ValueError):
        chunk_document(sample_document, chunk_size=0)
    with pytest.raises(ValueError):
        chunk_document(sample_document, chunk_size=10, overlap=10)
