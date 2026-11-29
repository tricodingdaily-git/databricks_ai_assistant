from __future__ import annotations

import time
from dataclasses import dataclass

from config.settings import Settings, settings

TABLE_NAMES = (
    "ai_docs_bronze", "ai_docs_silver", "ai_docs_chunks", "ai_docs_embeddings", "ai_docs_gold",
)


class DatabricksConfigurationError(RuntimeError):
    pass


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: tuple[tuple, ...]


class DatabricksClient:
    """Small SDK client. Uses unified auth/profile; no credentials are stored here."""

    def __init__(self, config: Settings = settings, workspace_client=None) -> None:
        self.config = config
        if not config.databricks_warehouse_id:
            raise DatabricksConfigurationError("Set DATABRICKS_WAREHOUSE_ID before connecting")
        if workspace_client is not None:
            self.workspace = workspace_client
        else:
            from databricks.sdk import WorkspaceClient

            self.workspace = WorkspaceClient(profile=config.databricks_profile or None)

    @property
    def qualified_schema(self) -> str:
        return f"{self._ident(self.config.databricks_catalog)}.{self._ident(self.config.databricks_schema)}"

    @staticmethod
    def _ident(value: str) -> str:
        if not value or not all(ch.isalnum() or ch == "_" for ch in value):
            raise ValueError(f"Invalid SQL identifier: {value!r}")
        return f"`{value}`"

    def execute(self, statement: str, *, timeout_seconds: int = 60) -> QueryResult:
        response = self.workspace.statement_execution.execute_statement(
            warehouse_id=self.config.databricks_warehouse_id,
            statement=statement,
            wait_timeout="10s",
            on_wait_timeout="CONTINUE",
        )
        deadline = time.monotonic() + timeout_seconds
        def state_value(current):
            value = getattr(getattr(current, "status", None), "state", None)
            return getattr(value, "value", value)

        while state_value(response) not in ("SUCCEEDED", "FAILED", "CANCELED"):
            if time.monotonic() > deadline:
                raise TimeoutError("Databricks SQL statement did not finish before timeout")
            response = self.workspace.statement_execution.get_statement(response.statement_id)
            time.sleep(0.5)
        state = state_value(response)
        if state != "SUCCEEDED":
            error = getattr(getattr(response, "status", None), "error", None)
            raise RuntimeError(f"Databricks SQL {state}: {error}")
        result = getattr(response, "result", None)
        manifest = getattr(response, "manifest", None)
        schema = getattr(manifest, "schema", None)
        columns = tuple(getattr(column, "name", "") for column in getattr(schema, "columns", ()) or ())
        rows = tuple(tuple(row) for row in (getattr(result, "data_array", None) or ()))
        return QueryResult(columns, rows)

    def inspect_target(self) -> dict[str, object]:
        tables = self.execute(f"SHOW TABLES IN {self.qualified_schema}")
        existing = {str(row[1]) for row in tables.rows if len(row) > 1}
        descriptions = {}
        for name in TABLE_NAMES:
            if name in existing:
                descriptions[name] = self.execute(f"DESCRIBE TABLE {self.qualified_schema}.{self._ident(name)}")
        volumes = self.execute(f"SHOW VOLUMES IN {self.qualified_schema}")
        volume_col = next((i for i, name in enumerate(volumes.columns) if name.casefold() == "name"), 2)
        volume_names = [str(row[volume_col]) for row in volumes.rows if len(row) > volume_col]
        return {"catalog": self.config.databricks_catalog, "schema": self.config.databricks_schema,
                "tables": sorted(existing), "project_tables": {name: name in existing for name in TABLE_NAMES},
                "descriptions": descriptions, "volumes": volume_names}

    def create_missing_tables(self) -> list[str]:
        """Create absent target tables after inspection; never replace existing tables."""
        inspection = self.inspect_target()
        existing = set(inspection["tables"])
        schemas = {
            "ai_docs_bronze": ("doc_id STRING, source_name STRING, source_path STRING, content_sha256 STRING, category STRING, ingested_at TIMESTAMP", {"doc_id", "source_name", "source_path", "content_sha256", "category", "ingested_at"}),
            "ai_docs_silver": ("doc_id STRING, source_name STRING, content_sha256 STRING, category STRING, page_count INT, extracted_text STRING, processed_at TIMESTAMP", {"doc_id", "source_name", "content_sha256", "category", "page_count", "extracted_text", "processed_at"}),
            "ai_docs_chunks": ("chunk_id STRING, doc_id STRING, chunk_index INT, page_number INT, chunk_text STRING, category STRING, source_name STRING", {"chunk_id", "doc_id", "chunk_index", "page_number", "chunk_text", "category", "source_name"}),
            "ai_docs_embeddings": ("chunk_id STRING, model_version STRING, dimension INT, embedding ARRAY<FLOAT>", {"chunk_id", "model_version", "dimension", "embedding"}),
            "ai_docs_gold": ("doc_id STRING, source_name STRING, category STRING, chunk_count INT, quality_pass BOOLEAN, refreshed_at TIMESTAMP", {"doc_id", "source_name", "category", "chunk_count", "quality_pass", "refreshed_at"}),
        }
        for name in existing.intersection(schemas):
            observed = inspection["descriptions"][name]
            actual_columns = {str(row[0]).strip().casefold() for row in observed.rows
                              if row and row[0] and not str(row[0]).startswith("#")}
            missing = schemas[name][1] - actual_columns
            if missing:
                raise DatabricksConfigurationError(
                    f"Existing table {name} is missing required columns {sorted(missing)}; no tables were changed")
        created = []
        for name, (columns, _) in schemas.items():
            if name not in existing:
                self.execute(f"CREATE TABLE {self.qualified_schema}.{self._ident(name)} ({columns}) USING DELTA")
                created.append(name)
        return created

    def verify_volume(self, volume_name: str | None = None) -> str:
        requested = volume_name or self.config.databricks_volume
        if not requested:
            raise DatabricksConfigurationError("Set DATABRICKS_VOLUME to an existing Unity Catalog volume")
        if not all(ch.isalnum() or ch == "_" for ch in requested):
            raise ValueError("Invalid Unity Catalog volume name")
        volume_result = self.execute(f"SHOW VOLUMES IN {self.qualified_schema}")
        rows = volume_result.rows
        volume_col = next((i for i, name in enumerate(volume_result.columns) if name.casefold() == "name"), 2)
        if not any(len(row) > volume_col and row[volume_col] == requested for row in rows):
            raise DatabricksConfigurationError(f"Volume {requested!r} was not found in {self.qualified_schema}")
        return f"/Volumes/{self.config.databricks_catalog}/{self.config.databricks_schema}/{requested}"

    def upload_jsonl(self, local_path: str, *, relative_path: str = "ingest.jsonl") -> str:
        volume_path = self.verify_volume()
        safe_relative = relative_path.replace("\\", "/").strip("/")
        if not safe_relative or ".." in safe_relative.split("/"):
            raise ValueError("relative_path must be a safe path inside the verified volume")
        target = f"{volume_path}/{safe_relative}"
        with open(local_path, "rb") as stream:
            self.workspace.files.upload(file_path=target, contents=stream.read(), overwrite=False)
        return target
