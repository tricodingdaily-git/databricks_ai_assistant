"""Retrieval result types with no heavy dependencies.

Kept separate from :mod:`retrieval.faiss_store` so lightweight consumers
(the public Streamlit demo, RAG service) can import ``SearchResult``
without installing FAISS.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    doc_id: str
    text: str
    source_name: str
    source_path: str
    category: str | None
    chunk_index: int
    page_number: int | None
    score: float
    version_id: str = ""
    # Component scores for relevance gating. ``score`` is the ranking score
    # (cosine for semantic-only, RRF for hybrid); these carry the raw
    # semantic cosine / lexical overlap when known.
    semantic_score: float | None = None
    lexical_score: float | None = None
