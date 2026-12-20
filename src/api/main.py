from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config.settings import settings
from embedding.local import EMBEDDING_DIMENSION, EmbeddingCache, SentenceTransformerEmbedder
from rag.service import OpenAIAnswerGenerator, RAGService
from retrieval.catalog import LocalDocumentStore
from retrieval.faiss_store import FaissVectorStore, SearchResult
from retrieval.hybrid import HybridRetriever


class SearchService(Protocol):
    def search(self, query: str, *, top_k: int, category: str | None = None) -> list[SearchResult]: ...


class ChatService(Protocol):
    def answer(self, question: str, *, top_k: int, category: str | None = None): ...


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    category: str | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    category: str | None = None


class DefaultSearchService:
    def __init__(self) -> None:
        self._retriever = None

    def _get(self):
        if self._retriever is None:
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
            self._retriever = HybridRetriever(store, embedder)
        return self._retriever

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
                generator = OpenAIAnswerGenerator(settings.openai_api_key, settings.openai_model)
            self._rag = RAGService(retriever, generator)
        return self._rag.answer(question, top_k=top_k, category=category)


def _result(result: SearchResult) -> dict:
    return asdict(result)


def create_app(*, search_service: SearchService | None = None, chat_service: ChatService | None = None,
               documents: LocalDocumentStore | None = None) -> FastAPI:
    search_service = search_service or DefaultSearchService()
    chat_service = chat_service or DefaultChatService(search_service)  # type: ignore[arg-type]
    documents = documents or LocalDocumentStore(settings.generated_dir / "documents.sqlite3")
    app = FastAPI(title="Lakehouse AI Knowledge Assistant", version="0.1.0")
    app.state.search_service = search_service
    app.state.chat_service = chat_service
    app.state.documents = documents

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "index_available": (
            (settings.vector_index_dir / "active_index.json").exists()
            or (settings.vector_index_dir / "chunks.faiss").exists())}

    @app.post("/search")
    def search(request: SearchRequest) -> dict:
        try:
            items = app.state.search_service.search(request.query, top_k=request.top_k, category=request.category)
            return {"query": request.query, "results": [_result(item) for item in items]}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/chat")
    def chat(request: ChatRequest) -> dict:
        try:
            result = app.state.chat_service.answer(request.question, top_k=request.top_k, category=request.category)
            return {"answer": result.answer, "references": [_result(item) for item in result.references]}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/documents")
    def list_documents() -> dict:
        return {"documents": app.state.documents.list_documents()}

    @app.get("/documents/{doc_id}")
    def get_document(doc_id: str) -> dict:
        document = app.state.documents.get_document(doc_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found")
        return document

    return app


app = create_app()
