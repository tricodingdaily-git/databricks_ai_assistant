from __future__ import annotations

import re
from collections import defaultdict
from typing import TYPE_CHECKING

from embedding.local import TextEmbedder
from retrieval.types import SearchResult

if TYPE_CHECKING:
    from retrieval.faiss_store import FaissVectorStore


def keyword_search(query: str, chunks, *, top_k: int = 5, category: str | None = None) -> list[SearchResult]:
    terms = {term.casefold() for term in re.findall(r"\w+", query) if len(term) > 1}
    if not terms:
        return []
    scored = []
    for chunk in chunks:
        if category is not None and chunk.category != category:
            continue
        text_terms = {term.casefold() for term in re.findall(r"\w+", chunk.text)}
        overlap = len(terms & text_terms)
        if overlap:
            scored.append((overlap / len(terms), chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [SearchResult(**chunk.__dict__, score=float(score), lexical_score=float(score)) for score, chunk in scored[:top_k]]


class HybridRetriever:
    def __init__(self, store: FaissVectorStore, embedder: TextEmbedder) -> None:
        self.store = store
        self.embedder = embedder

    def search(self, query: str, *, top_k: int = 5, category: str | None = None,
               semantic_weight: float = 0.65) -> list[SearchResult]:
        if not 0 <= semantic_weight <= 1:
            raise ValueError("semantic_weight must be between zero and one")
        semantic = self.store.search(query, self.embedder, top_k=max(top_k * 4, top_k), category=category)
        lexical = keyword_search(query, self.store.chunks, top_k=max(top_k * 4, top_k), category=category)
        semantic_rank = {result.chunk_id: rank for rank, result in enumerate(semantic, start=1)}
        lexical_rank = {result.chunk_id: rank for rank, result in enumerate(lexical, start=1)}
        semantic_scores = {r.chunk_id: r.semantic_score for r in semantic}
        lexical_scores = {r.chunk_id: r.lexical_score for r in lexical}
        by_id = {result.chunk_id: result for result in semantic + lexical}
        combined = []
        for chunk_id, result in by_id.items():
            s = semantic_weight / (60 + semantic_rank[chunk_id]) if chunk_id in semantic_rank else 0
            k = (1 - semantic_weight) / (60 + lexical_rank[chunk_id]) if chunk_id in lexical_rank else 0
            combined.append((s + k, result))
        combined.sort(key=lambda item: item[0], reverse=True)
        return [SearchResult(**{**result.__dict__, "score": float(score),
                                "semantic_score": semantic_scores.get(result.chunk_id),
                                "lexical_score": lexical_scores.get(result.chunk_id)})
                for score, result in combined[:top_k]]
