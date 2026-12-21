from __future__ import annotations

import hmac
import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import asdict
from typing import Protocol

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from config.settings import settings
from embedding.local import EMBEDDING_DIMENSION, EmbeddingCache, SentenceTransformerEmbedder
from rag.service import OpenAIAnswerGenerator, RAGService
from retrieval.catalog import LocalDocumentStore, document_summary
from retrieval.faiss_store import FaissVectorStore, SearchResult
from retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)
_UNSET = object()
MAX_TOP_K = 10


class SearchService(Protocol):
    def search(self, query: str, *, top_k: int, category: str | None = None) -> list[SearchResult]: ...


class ChatService(Protocol):
    def answer(self, question: str, *, top_k: int, category: str | None = None): ...


class _TextRequest(BaseModel):
    top_k: int = Field(default=5, ge=1, le=MAX_TOP_K)
    category: str | None = Field(default=None, max_length=100)

    @field_validator("category")
    @classmethod
    def _strip_category(cls, value: str | None) -> str | None:
        return value.strip() or None if value else None


class SearchRequest(_TextRequest):
    query: str = Field(min_length=1, max_length=2000)

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


class ChatRequest(_TextRequest):
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class DefaultSearchService:
    def __init__(self) -> None:
        self._retriever = None
        self._lock = threading.Lock()

    def _get(self):
        if self._retriever is not None:
            return self._retriever
        with self._lock:
            if self._retriever is None:
                self._retriever = self._build()
        return self._retriever

    def _build(self):
        index_present = ((settings.vector_index_dir / "active_index.json").exists()
                         or (settings.vector_index_dir / "chunks.faiss").exists())
        current_chunks = LocalDocumentStore(
            settings.generated_dir / "documents.sqlite3").all_chunks()
        if not current_chunks:
            return None
        embedder = SentenceTransformerEmbedder(settings.model_name, settings.batch_size, settings.model_revision)
        store = (FaissVectorStore.load(settings.vector_index_dir) if index_present
                 else FaissVectorStore(dimension=EMBEDDING_DIMENSION))
        if (not index_present
                or store.model_version != embedder.model_version
                or {chunk.chunk_id for chunk in store.chunks} != {chunk.chunk_id for chunk in current_chunks}):
            vectors = EmbeddingCache(settings.embedding_cache).get_or_create(current_chunks, embedder)
            store.rebuild(current_chunks, vectors, model_version=embedder.model_version)
            store.save(settings.vector_index_dir)
        return HybridRetriever(store, embedder)

    def search(self, query: str, *, top_k: int, category: str | None = None) -> list[SearchResult]:
        retriever = self._get()
        return retriever.search(query, top_k=top_k, category=category) if retriever else []


class DefaultChatService:
    def __init__(self, search_service: DefaultSearchService) -> None:
        self.search_service = search_service
        self._rag = None

    def answer(self, question: str, *, top_k: int, category: str | None = None):
        if self._rag is None:
            retriever = self.search_service._get()
            if retriever is None:
                class EmptyRetriever:
                    def search(self, *args, **kwargs): return []
                retriever = EmptyRetriever()
            generator = None
            if settings.openai_api_key:
                generator = OpenAIAnswerGenerator(
                    settings.openai_api_key, settings.openai_model,
                    max_tokens=settings.llm_max_tokens,
                    timeout_seconds=settings.llm_timeout_seconds)
            self._rag = RAGService(
                retriever, generator,
                min_semantic_score=settings.rag_min_semantic_score,
                min_lexical_score=settings.rag_min_lexical_score,
                max_context_chars=settings.rag_max_context_chars)
        return self._rag.answer(question, top_k=top_k, category=category)


class _RateLimiter:
    """Small in-process sliding-window limiter (per client IP, per bucket)."""

    def __init__(self) -> None:
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, bucket: str, client: str, limit_per_minute: int) -> None:
        if limit_per_minute <= 0:
            return
        now = time.monotonic()
        with self._lock:
            hits = self._hits[(bucket, client)]
            while hits and hits[0] <= now - 60:
                hits.popleft()
            if len(hits) >= limit_per_minute:
                raise HTTPException(status_code=429, detail="Rate limit exceeded; try again later")
            hits.append(now)


def _result(result: SearchResult) -> dict:
    return asdict(result)


def create_app(*, search_service: SearchService | None = None, chat_service: ChatService | None = None,
               documents: LocalDocumentStore | None = None,
               api_key=_UNSET, cors_origins=None,
               rate_limit_per_minute: int | None = None,
               chat_rate_limit_per_minute: int | None = None) -> FastAPI:
    """Build the API.

    Protected endpoints require ``X-API-Key`` (or ``Authorization: Bearer``)
    matching ``API_KEY``. If no key is configured they fail closed with 503;
    pass ``api_key=None`` explicitly only for local tests/demos that accept
    unauthenticated access. ``GET /health`` stays public.
    """
    search_service = search_service or DefaultSearchService()
    chat_service = chat_service or DefaultChatService(search_service)  # type: ignore[arg-type]
    documents = documents or LocalDocumentStore(settings.generated_dir / "documents.sqlite3")
    resolved_key = settings.api_key if api_key is _UNSET else api_key
    origins = list(settings.api_cors_origins if cors_origins is None else cors_origins)
    general_limit = (settings.api_rate_limit_per_minute
                     if rate_limit_per_minute is None else rate_limit_per_minute)
    chat_limit = (settings.chat_rate_limit_per_minute
                  if chat_rate_limit_per_minute is None else chat_rate_limit_per_minute)
    limiter = _RateLimiter()

    app = FastAPI(title="Lakehouse AI Knowledge Assistant", version="0.1.0")
    if origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=origins, allow_credentials=False,
            allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type", "X-API-Key"])
    app.state.search_service = search_service
    app.state.chat_service = chat_service
    app.state.documents = documents

    def require_api_key(request: Request) -> None:
        if resolved_key is None and api_key is None:
            return  # explicit local/test opt-out only
        if not resolved_key:
            raise HTTPException(status_code=503, detail="API_KEY is not configured on the server")
        supplied = request.headers.get("x-api-key") or ""
        if not supplied:
            auth = request.headers.get("authorization", "")
            supplied = auth.removeprefix("Bearer ").strip() if auth.startswith("Bearer ") else ""
        if not supplied or not hmac.compare_digest(supplied, resolved_key):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    def rate_limited(bucket: str, limit: int):
        def dependency(request: Request) -> None:
            client = request.client.host if request.client else "unknown"
            limiter.check(bucket, client, limit)
        return dependency

    protected = [Depends(require_api_key)]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "index_available": (
            (settings.vector_index_dir / "active_index.json").exists()
            or (settings.vector_index_dir / "chunks.faiss").exists())}

    @app.post("/search", dependencies=[*protected, Depends(rate_limited("search", general_limit))])
    def search(request: SearchRequest) -> dict:
        try:
            items = app.state.search_service.search(request.query, top_k=request.top_k, category=request.category)
            return {"query": request.query, "results": [_result(item) for item in items]}
        except HTTPException:
            raise
        except Exception:
            logger.exception("search failed")
            raise HTTPException(status_code=503, detail="Search service unavailable") from None

    @app.post("/chat", dependencies=[*protected, Depends(rate_limited("chat", chat_limit))])
    def chat(request: ChatRequest) -> dict:
        try:
            result = app.state.chat_service.answer(request.question, top_k=request.top_k, category=request.category)
            return {"answer": result.answer, "references": [_result(item) for item in result.references]}
        except HTTPException:
            raise
        except Exception:
            logger.exception("chat failed")
            raise HTTPException(status_code=503, detail="Chat service unavailable") from None

    @app.get("/documents", dependencies=[*protected, Depends(rate_limited("documents", general_limit))])
    def list_documents() -> dict:
        return {"documents": [document_summary(doc) for doc in app.state.documents.list_documents()]}

    @app.get("/documents/{doc_id}", dependencies=[*protected, Depends(rate_limited("documents", general_limit))])
    def get_document(doc_id: str) -> dict:
        document = app.state.documents.get_document(doc_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found")
        return document_summary(document)

    return app


app = create_app()
