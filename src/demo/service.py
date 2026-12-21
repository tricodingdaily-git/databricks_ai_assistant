"""Public-demo service: synthetic PDFs, in-memory retrieval, no LLM key.

Answers are extractive: the generator only quotes sentences from the
retrieved synthetic excerpts and cites them, so the public demo needs no
OpenAI/Databricks key, spends nothing per question, and cannot invent
policy. The relevance gate in :class:`rag.service.RAGService` still runs
first, so unrelated questions return ``NO_EVIDENCE``.
"""

from __future__ import annotations

import hashlib
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from demo.synthetic import SYNTHETIC_DOCUMENTS, write_synthetic_pdfs
from ingestion.pdf import extract_pdf
from processing.chunking import TextChunk, chunk_document
from rag.service import ChatResponse, RAGService

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were",
    "for", "on", "with", "as", "by", "at", "from", "that", "this", "it", "its",
    "be", "been", "has", "have", "had", "not", "but", "they", "their", "which",
    "how", "what", "when", "where", "who", "many", "much", "do", "does", "can",
}


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.casefold()) if len(w) > 2 and w not in _STOPWORDS}


@dataclass(frozen=True)
class DemoResult:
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
    semantic_score: float | None = None
    lexical_score: float | None = None


class DeterministicHashingEmbedder:
    """Bag-of-words hashing embedder for tests/offline smoke only.

    Not a semantic model: it exists so CI and headless smoke checks can run
    the full demo pipeline without downloading MiniLM/torch. The deployed
    demo uses Sentence Transformers (see ``build_demo_service``).
    """

    model_version = "hashing-demo-384-v1"
    dimension = 384

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in _WORD.findall(text.casefold()):
                digest = hashlib.sha256(word.encode("utf-8")).digest()
                vectors[row, int.from_bytes(digest[:2], "little") % self.dimension] += 1.0
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors


class NumpyRetriever:
    """Cosine + lexical retrieval over the handful of demo chunks.

    Avoids a FAISS dependency in the public demo image; the product path
    keeps FAISS/HybridRetriever for real corpora.
    """

    def __init__(self, chunks: list[TextChunk], vectors: np.ndarray, embedder) -> None:
        self.chunks = chunks
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.embedder = embedder

    def search(self, query: str, *, top_k: int = 5,
               category: str | None = None) -> list[DemoResult]:
        if not self.chunks or top_k <= 0:
            return []
        query_vector = np.asarray(self.embedder.encode([query]), dtype=np.float32)[0]
        semantic = self.vectors @ query_vector
        query_words = _words(query)
        results = []
        for chunk, score in zip(self.chunks, semantic, strict=True):
            if category is not None and chunk.category != category:
                continue
            chunk_words = _words(chunk.text)
            lexical = (len(query_words & chunk_words) / len(query_words)
                       if query_words else 0.0)
            results.append(DemoResult(
                chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, text=chunk.text,
                source_name=chunk.source_name, source_path=chunk.source_path,
                category=chunk.category, chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                score=float(0.65 * float(score) + 0.35 * lexical),
                version_id=chunk.version_id,
                semantic_score=float(score), lexical_score=float(lexical)))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]


class ExtractiveAnswerGenerator:
    """Quote the best-matching excerpt sentences, with citations.

    Implements the ``AnswerGenerator`` protocol without any LLM: output is
    verbatim synthetic-document text, so grounding checks pass by
    construction and no API key or per-question spend exists.
    """

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def generate(self, question: str, context: str) -> str:
        question_words = _words(question)
        candidates: list[tuple[float, int, str]] = []
        for match in re.finditer(r"\[(\d+)\] <excerpt[^>]*>\n(.*?)\n</excerpt>",
                                 context, flags=re.DOTALL):
            label = int(match.group(1))
            for sentence in re.split(r"(?<=[.!?])\s+", match.group(2).replace("\n", " ")):
                sentence = sentence.strip()
                if len(sentence) < 25:
                    continue
                overlap = len(question_words & _words(sentence))
                candidates.append((overlap, label, sentence))
        candidates.sort(key=lambda item: item[0], reverse=True)
        picked: list[str] = []
        seen: set[str] = set()
        for overlap, label, sentence in candidates:
            if overlap < 2 or sentence in seen or "(Synthetic Demo)" in sentence:
                continue
            seen.add(sentence)
            # Cite before the full stop so sentence-level grounding sees it.
            picked.append(f"{sentence.rstrip('.!?')} [{label}].")
            if len(picked) >= self.max_sentences:
                break
        return " ".join(picked)


class DemoService:
    def __init__(self, rag: RAGService, retriever: NumpyRetriever,
                 documents: list[dict], *, chunks=None, vectors=None,
                 embedder=None) -> None:
        self._rag = rag
        self._retriever = retriever
        self._documents = documents
        self._chunks = list(chunks) if chunks is not None else list(retriever.chunks)
        self._vectors = (np.asarray(vectors, dtype=np.float32)
                         if vectors is not None else retriever.vectors)
        self._embedder = embedder if embedder is not None else retriever.embedder

    def with_upload(self, uploaded, *, include_synthetic: bool = True) -> DemoService:
        """New session-scoped service; the shared synthetic service is untouched."""
        chunks = (list(self._chunks) if include_synthetic else []) + list(uploaded.chunks)
        vectors = (np.vstack([self._vectors, uploaded.vectors])
                   if include_synthetic else np.asarray(uploaded.vectors, dtype=np.float32))
        documents = ([dict(doc) for doc in self._documents]
                     if include_synthetic else []) + [dict(uploaded.metadata)]
        retriever = NumpyRetriever(chunks, vectors, self._embedder)
        rag = RAGService(retriever, ExtractiveAnswerGenerator(),
                         min_semantic_score=0.25, min_lexical_score=0.34)
        return DemoService(rag, retriever, documents, chunks=chunks,
                           vectors=vectors, embedder=self._embedder)

    def process_upload(self, data: bytes, filename: str | None):
        from demo.upload import process_upload

        return process_upload(data, filename, self._embedder)

    def answer(self, question: str, *, top_k: int = 3,
               category: str | None = None) -> ChatResponse:
        return self._rag.answer(question, top_k=top_k, category=category)

    def search(self, query: str, *, top_k: int = 3,
               category: str | None = None) -> list[DemoResult]:
        return self._retriever.search(query, top_k=top_k, category=category)

    def documents(self) -> list[dict]:
        return [dict(doc) for doc in self._documents]


def build_demo_service(embedder=None, *, workdir: str | Path | None = None) -> DemoService:
    """Generate synthetic PDFs, ingest, chunk, embed and wire the RAG gate."""
    if embedder is None:
        from config.settings import settings
        from embedding.local import SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(
            settings.model_name, settings.batch_size, settings.model_revision)

    directory = Path(workdir) if workdir else Path(
        tempfile.mkdtemp(prefix="lakehouse-demo-"))
    paths = write_synthetic_pdfs(directory)
    chunks: list[TextChunk] = []
    documents: list[dict] = []
    for spec, path in zip(SYNTHETIC_DOCUMENTS, paths, strict=True):
        document = extract_pdf(path, source_path=f"demo/{spec.filename}",
                               category=spec.category)
        doc_chunks = chunk_document(document, chunk_size=700, overlap=100)
        chunks.extend(doc_chunks)
        documents.append({
            "source_name": spec.filename,
            "title": spec.title,
            "category": spec.category,
            "page_count": len(document.page_texts),
            "chunk_count": len(doc_chunks),
            "synthetic": True,
        })
    vectors = np.asarray(embedder.encode([chunk.text for chunk in chunks]),
                         dtype=np.float32)
    retriever = NumpyRetriever(chunks, vectors, embedder)
    rag = RAGService(retriever, ExtractiveAnswerGenerator(),
                     min_semantic_score=0.25, min_lexical_score=0.34)
    return DemoService(rag, retriever, documents, chunks=chunks,
                       vectors=vectors, embedder=embedder)
