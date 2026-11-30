from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


class DocumentValidationError(ValueError):
    """Raised when a source PDF is invalid or has no usable text."""


@dataclass(frozen=True)
class ExtractedDocument:
    doc_id: str
    source_name: str
    source_path: str
    content_sha256: str
    page_texts: tuple[str, ...]
    category: str | None = None

    @property
    def text(self) -> str:
        return "\n\n".join(page for page in self.page_texts if page.strip())


def extract_pdf(path: str | Path, *, category: str | None = None, max_bytes: int = 100_000_000) -> ExtractedDocument:
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise DocumentValidationError(f"PDF does not exist: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise DocumentValidationError("Only .pdf files are supported")
    if pdf_path.stat().st_size == 0:
        raise DocumentValidationError("PDF is empty")
    if pdf_path.stat().st_size > max_bytes:
        raise DocumentValidationError(f"PDF exceeds the {max_bytes}-byte size limit")

    raw = pdf_path.read_bytes()
    if not raw.startswith(b"%PDF-"):
        raise DocumentValidationError("File does not have a PDF header")
    # Avoid handing obviously truncated files to the parser's recovery loop.
    if b"%%EOF" not in raw[-4096:]:
        raise DocumentValidationError("PDF is truncated or missing its EOF marker")
    digest = hashlib.sha256(raw).hexdigest()
    try:
        reader = PdfReader(pdf_path, strict=False)
        if reader.is_encrypted:
            raise DocumentValidationError("Encrypted PDFs are not supported")
        pages = tuple((page.extract_text() or "").strip() for page in reader.pages)
    except DocumentValidationError:
        raise
    except Exception as exc:
        raise DocumentValidationError(f"Could not read PDF: {exc}") from exc
    if not any(page.strip() for page in pages):
        raise DocumentValidationError("PDF contains no extractable text (scanned PDFs need OCR)")

    return ExtractedDocument(
        doc_id=digest,
        source_name=pdf_path.name,
        source_path=str(pdf_path.resolve()),
        content_sha256=digest,
        page_texts=pages,
        category=category,
    )
