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
    databricks_catalog: str = os.getenv("DATABRICKS_CATALOG", "workspace")
    databricks_schema: str = os.getenv("DATABRICKS_SCHEMA", "ai_agent")
    databricks_volume: str | None = os.getenv("DATABRICKS_VOLUME", "ai_documents")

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
