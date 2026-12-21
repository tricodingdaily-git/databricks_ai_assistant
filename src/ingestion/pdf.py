from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from ingestion.identity import LogicalPathError, normalize_source_path as _normalize_source_path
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
    version_id: str = ""
    is_current: bool = True

    @property
    def text(self) -> str:
        return "\n\n".join(page for page in self.page_texts if page.strip())


def normalize_source_path(source_path: str | Path) -> str:
    """Return a portable logical path; absolute and traversal paths are rejected."""
    try:
        return _normalize_source_path(source_path)
    except LogicalPathError as exc:
        raise DocumentValidationError(str(exc)) from exc


def extract_pdf(path: str | Path, *, source_path: str | Path | None = None,
                category: str | None = None, max_bytes: int = 100_000_000) -> ExtractedDocument:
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
    canonical_path = normalize_source_path(source_path if source_path is not None else pdf_path.name)
    doc_id = hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()
    version_id = hashlib.sha256(f"{doc_id}:{digest}".encode("utf-8")).hexdigest()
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
        doc_id=doc_id,
        source_name=pdf_path.name,
        source_path=canonical_path,
        content_sha256=digest,
        page_texts=pages,
        version_id=version_id,
        category=category,
    )
