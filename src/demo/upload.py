"""Capped, session-only PDF upload for the public demo.

The uploaded bytes are parsed from memory (``io.BytesIO``) and never
written to disk, a database or any shared index. The resulting chunks and
vectors live only in the visitor's Streamlit session state and vanish on
remove/session end. Caps bound abuse on the free public URL.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pypdf import PdfReader

from ingestion.pdf import ExtractedDocument
from processing.chunking import TextChunk, chunk_document

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_PAGES = 20
MAX_UPLOAD_CHARS = 60_000
MAX_UPLOAD_CHUNKS = 100
UPLOAD_CATEGORY = "Uploaded"

UPLOAD_WARNING = (
    "Try your own PDF (session-only): max 5 MB, 20 pages, one file at a "
    "time. It is processed in memory for this browser session only — not "
    "stored, shared or kept after you remove it or the session ends. "
    "Do NOT upload private, client or confidential documents to this "
    "public demo."
)


class DemoUploadError(ValueError):
    """Friendly, user-safe upload validation failure."""


@dataclass(frozen=True)
class UploadedDocument:
    metadata: dict
    chunks: list[TextChunk]
    vectors: np.ndarray
    content_sha256: str


def sanitise_filename(filename: str | None) -> str:
    """Basename only, safe characters, forced .pdf suffix, bounded length."""
    name = Path((filename or "uploaded.pdf").replace("\\", "/")).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(name).stem).strip(".-_") or "uploaded"
    return f"{stem[:80]}.pdf"


def process_upload(data: bytes, filename: str | None, embedder) -> UploadedDocument:
    """Validate, extract, chunk and embed one uploaded PDF from memory."""
    if not data:
        raise DemoUploadError("That file is empty. Choose a PDF with text.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise DemoUploadError(
            f"PDF is too large for the demo (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
    safe_name = sanitise_filename(filename)
    if not (filename or "").casefold().endswith(".pdf") or not data.startswith(b"%PDF-"):
        raise DemoUploadError("Only PDF files are supported in the demo.")
    if b"%%EOF" not in data[-4096:]:
        raise DemoUploadError("That PDF looks truncated or corrupted. Try another file.")

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception:  # noqa: BLE001
                unlocked = 0
            if not unlocked:
                raise DemoUploadError(
                    "That PDF is password-protected. Remove the password and retry.")
        page_count = len(reader.pages)
        if page_count == 0:
            raise DemoUploadError("That PDF has no pages.")
        if page_count > MAX_UPLOAD_PAGES:
            raise DemoUploadError(
                f"Demo uploads are capped at {MAX_UPLOAD_PAGES} pages "
                f"(this PDF has {page_count}).")
        page_texts = tuple((page.extract_text() or "").strip()
                           for page in reader.pages)
    except DemoUploadError:
        raise
    except Exception:  # noqa: BLE001 - never leak parser internals to visitors
        raise DemoUploadError(
            "Could not read that PDF. It may be corrupted; try another file.") from None

    total_chars = sum(len(page) for page in page_texts)
    if total_chars == 0:
        raise DemoUploadError(
            "No extractable text found — scanned/image PDFs need OCR, "
            "which the demo does not run.")
    if total_chars > MAX_UPLOAD_CHARS:
        raise DemoUploadError(
            f"That PDF has too much text for the demo "
            f"(max about {MAX_UPLOAD_CHARS:,} characters).")

    digest = hashlib.sha256(data).hexdigest()
    document = ExtractedDocument(
        doc_id=hashlib.sha256(f"upload:{digest}".encode()).hexdigest(),
        source_name=safe_name,
        source_path=f"uploaded/{safe_name}",
        content_sha256=digest,
        page_texts=page_texts,
        category=UPLOAD_CATEGORY,
        version_id=digest,
    )
    chunks = chunk_document(document, chunk_size=700, overlap=100)
    if not chunks:
        raise DemoUploadError("No usable text chunks could be built from that PDF.")
    if len(chunks) > MAX_UPLOAD_CHUNKS:
        raise DemoUploadError(
            f"That PDF produced too many chunks for the demo "
            f"(max {MAX_UPLOAD_CHUNKS}).")
    vectors = np.asarray(embedder.encode([chunk.text for chunk in chunks]),
                         dtype=np.float32)
    metadata = {
        "source_name": safe_name,
        "title": f"{safe_name} (your upload, session-only)",
        "category": UPLOAD_CATEGORY,
        "page_count": page_count,
        "chunk_count": len(chunks),
        "synthetic": False,
        "uploaded": True,
    }
    return UploadedDocument(metadata, chunks, vectors, digest)
