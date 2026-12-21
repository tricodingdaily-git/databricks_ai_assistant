from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    data_dir: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
    model_name: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    model_revision: str = os.getenv("EMBEDDING_MODEL_REVISION", "main")
    batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    source_namespace: str = os.getenv("SOURCE_NAMESPACE", "auto")
    top_k: int = int(os.getenv("TOP_K", "5"))
    llm_provider: str = os.getenv("LLM_PROVIDER", "openai")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    databricks_host: str | None = os.getenv("DATABRICKS_HOST")
    databricks_profile: str | None = os.getenv("DATABRICKS_PROFILE")
    databricks_warehouse_id: str | None = os.getenv("DATABRICKS_WAREHOUSE_ID")
    databricks_catalog: str = os.getenv("DATABRICKS_CATALOG", "tricodingdaily")
    databricks_schema: str = os.getenv("DATABRICKS_SCHEMA", "lakehouse_ai")
    databricks_volume: str | None = os.getenv("DATABRICKS_VOLUME", "landing")
    # API / RAG hardening. API_KEY has no default: protected endpoints fail
    # closed (503) until it is set. CORS is empty (no cross-origin) by default.
    api_key: str | None = os.getenv("API_KEY") or None
    api_cors_origins: tuple[str, ...] = tuple(
        origin.strip() for origin in os.getenv("API_CORS_ORIGINS", "").split(",") if origin.strip())
    api_rate_limit_per_minute: int = int(os.getenv("API_RATE_LIMIT_PER_MINUTE", "60"))
    chat_rate_limit_per_minute: int = int(os.getenv("CHAT_RATE_LIMIT_PER_MINUTE", "20"))
    # Embedder-specific gate (see rag.service.min_semantic_score_for_model):
    # BGE cosine scores run ~0.25 higher than MiniLM, so default by model
    # unless RAG_MIN_SEMANTIC_SCORE explicitly overrides.
    rag_min_semantic_score: float = float(os.getenv(
        "RAG_MIN_SEMANTIC_SCORE",
        "0.50" if "bge" in os.getenv("EMBEDDING_MODEL", "").casefold() else "0.25"))
    rag_min_lexical_score: float = float(os.getenv("RAG_MIN_LEXICAL_SCORE", "0.34"))
    rag_max_context_chars: int = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "12000"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "512"))
    llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))

    @property
    def generated_dir(self) -> Path:
        return self.data_dir / "generated"

    @property
    def embedding_cache(self) -> Path:
        return self.generated_dir / "embeddings.sqlite3"

    @property
    def vector_index_dir(self) -> Path:
        return self.generated_dir / "faiss"


settings = Settings()
