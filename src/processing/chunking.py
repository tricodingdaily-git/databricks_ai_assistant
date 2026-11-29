from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from ingestion.pdf import ExtractedDocument


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    doc_id: str
    text: str
    source_name: str
    source_path: str
    category: str | None
    chunk_index: int
    page_number: int | None = None


def chunk_document(document: ExtractedDocument, *, chunk_size: int = 1000, overlap: int = 150) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be nonnegative and smaller than chunk_size")
    chunks: list[TextChunk] = []
    step = chunk_size - overlap
    for page_number, page_text in enumerate(document.page_texts, start=1):
        text = re.sub(r"\s+", " ", page_text).strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            # Prefer a nearby word boundary when it does not make tiny chunks.
            if end < len(text):
                boundary = text.rfind(" ", start + chunk_size // 2, end)
                if boundary > start:
                    end = boundary
            fragment = text[start:end].strip()
            if fragment:
                index = len(chunks)
                stable = hashlib.sha256(f"{document.doc_id}:{page_number}:{index}:{fragment}".encode()).hexdigest()
                chunks.append(TextChunk(stable, document.doc_id, fragment, document.source_name,
                                        document.source_path, document.category, index, page_number))
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)
    return chunks
