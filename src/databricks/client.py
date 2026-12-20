from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from databricks.sdk.service.sql import ExecuteStatementRequestOnWaitTimeout

from databricks.validation import (
    MERGE_KEYS,
    TABLE_COLUMNS,
    require_write_authorization,
    validate_existing_table_schema,
    validate_jsonl,
)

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
        self._validate_configured_target()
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

    @property
    def volume_path(self) -> str:
        return f"/Volumes/{self.config.databricks_catalog}/{self.config.databricks_schema}/{self.config.databricks_volume}"

    def _validate_configured_target(self) -> None:
        expected = ("workspace", "ai_agent", "ai_documents")
        actual = (self.config.databricks_catalog, self.config.databricks_schema, self.config.databricks_volume)
        if actual != expected:
            raise DatabricksConfigurationError(
                "Databricks target is fixed to catalog workspace, schema ai_agent, and volume ai_documents; "
                "configure those exact values. No fallback target is used."
            )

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
            on_wait_timeout=ExecuteStatementRequestOnWaitTimeout.CONTINUE,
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
        catalogs_result = self.execute("SHOW CATALOGS")
        catalog_col = next((i for i, name in enumerate(catalogs_result.columns)
                            if name.casefold() == "catalog"), 0)
        catalogs = {str(row[catalog_col]) for row in catalogs_result.rows if len(row) > catalog_col}
        if self.config.databricks_catalog not in catalogs:
            raise DatabricksConfigurationError(f"Configured catalog {self.config.databricks_catalog!r} was not found")
        schemas_result = self.execute(f"SHOW SCHEMAS IN {self._ident(self.config.databricks_catalog)}")
        schema_col = next((i for i, name in enumerate(schemas_result.columns)
                           if name.casefold() in ("database_name", "schema_name", "namespace")), 0)
        schemas = {str(row[schema_col]) for row in schemas_result.rows if len(row) > schema_col}
        if self.config.databricks_schema not in schemas:
            raise DatabricksConfigurationError(
                f"Configured schema {self.config.databricks_catalog}.{self.config.databricks_schema} was not found"
            )
        tables = self.execute(f"SHOW TABLES IN {self.qualified_schema}")
        existing = {str(row[1]) for row in tables.rows if len(row) > 1}
        descriptions = {}
        for name in TABLE_NAMES:
            if name in existing:
                descriptions[name] = self.execute(f"DESCRIBE TABLE {self.qualified_schema}.{self._ident(name)}")
                validate_existing_table_schema(name, descriptions[name].rows)
        volumes = self.execute(f"SHOW VOLUMES IN {self.qualified_schema}")
        normalized_columns = [name.casefold().replace("_", "") for name in volumes.columns]
        volume_col = next((i for i, name in enumerate(normalized_columns)
                           if name in ("name", "volumename", "volume")), None)
        if volume_col is None:
            # Older result shapes may expose the volume name as the third field.
            scope_columns = {"catalog", "catalogname", "database", "databasename", "schema", "schemaname"}
            if (len(normalized_columns) > 2
                    and normalized_columns[0] in scope_columns
                    and normalized_columns[1] in scope_columns):
                volume_col = 2
            else:
                raise DatabricksConfigurationError(
                    "Unexpected SHOW VOLUMES result schema: expected a name/volumeName column "
                    f"or a supported three-column scope shape; found {list(volumes.columns)!r}"
                )
        volume_names = [str(row[volume_col]) for row in volumes.rows if len(row) > volume_col]
        if any(len(row) <= volume_col for row in volumes.rows):
            raise DatabricksConfigurationError(
                f"Unexpected SHOW VOLUMES row shape for columns {list(volumes.columns)!r}"
            )
        if self.config.databricks_volume not in volume_names:
            raise DatabricksConfigurationError(
                f"Configured volume {self.config.databricks_volume!r} was not found in {self.qualified_schema}"
            )
        return {"catalog": self.config.databricks_catalog, "schema": self.config.databricks_schema,
                "volume": self.config.databricks_volume, "volume_path": self.volume_path,
                "catalogs": sorted(catalogs), "schemas": sorted(schemas),
                "tables": sorted(existing), "project_tables": {name: name in existing for name in TABLE_NAMES},
                "descriptions": descriptions, "volumes": volume_names}

    def preflight_tables(self) -> dict[str, object]:
        """Read-only target readiness report; uses only SHOW, DESCRIBE and SELECT."""
        inventory = self.execute(f"SHOW TABLES IN {self.qualified_schema}")
        existing = {str(row[1]) for row in inventory.rows if len(row) > 1}
        report: dict[str, object] = {"status": "READY", "tables": {}}
        for name in TABLE_NAMES:
            qualified = f"{self.qualified_schema}.{self._ident(name)}"
            item = {"table_name": name, "exists": name in existing, "schema_status": "UNKNOWN",
                    "missing_columns": [], "unexpected_columns": [], "key_columns": [MERGE_KEYS[name]],
                    "null_key_count": None, "duplicate_key_count": None, "relationships": [],
                    "status": "UNKNOWN", "failures": []}
            if name not in existing:
                item.update(status="NOT_READY", schema_status="MISSING")
                item["failures"].append("table missing")
                report["tables"][name] = item
                continue
            try:
                desc = self.execute(f"DESCRIBE TABLE {qualified}")
                observed = {str(row[0]).casefold(): str(row[1]) for row in desc.rows
                            if len(row) > 1 and str(row[0]).strip() and not str(row[0]).startswith("#")}
                expected = TABLE_COLUMNS[name]
                item["missing_columns"] = sorted(set(expected) - set(observed))
                item["unexpected_columns"] = sorted(set(observed) - set(expected))
                validate_existing_table_schema(name, [(k, v) for k, v in observed.items()])
                item["schema_status"] = "PASS"
                key = self._ident(MERGE_KEYS[name])
                counts = self.execute(f"SELECT COUNT_IF({key} IS NULL), COUNT(*) - COUNT(DISTINCT {key}) FROM {qualified}")
                nulls, duplicates = map(int, counts.rows[0])
                item.update(null_key_count=nulls, duplicate_key_count=duplicates)
                if nulls or duplicates:
                    item["failures"].append("null or duplicate merge keys")
                item["status"] = "READY" if not item["failures"] else "NOT_READY"
            except Exception as exc:
                item["failures"].append(type(exc).__name__)
                item["status"] = "BLOCKED" if isinstance(exc, PermissionError) else "UNKNOWN"
            report["tables"][name] = item
        if any(value["status"] != "READY" for value in report["tables"].values()):
            report["status"] = "NOT_READY"
        return report

    def create_missing_tables(self, *, input_path: str | Path | None = None,
                              write_enabled: bool = False, confirmation: str = "") -> list[str]:
        """Create absent target tables only after explicit, confirmed write authorization."""
        require_write_authorization(write_enabled, confirmation, self.config.databricks_catalog,
                                    self.config.databricks_schema)
        if input_path is None:
            raise DatabricksConfigurationError("A validated JSONL input_path is required before table creation")
        validate_jsonl(input_path)
        inspection = self.inspect_target()
        existing = set(inspection["tables"])
        schemas = {name: (", ".join(f"{column} {kind.upper()}" for column, kind in columns.items()), set(columns))
                   for name, columns in TABLE_COLUMNS.items()}
        for name in existing.intersection(schemas):
            validate_existing_table_schema(name, inspection["descriptions"][name].rows)
        missing = [name for name in schemas if name not in existing]
        print(f"Write target: {inspection['catalog']}.{inspection['schema']}")
        print(f"Configured volume: {inspection['volume']} ({inspection['volume_path']}/)")
        print(f"Existing project tables: {sorted(existing.intersection(schemas))}")
        print("Planned DDL actions: " + (", ".join(f"CREATE {name}" for name in missing) if missing else "none"))
        created = []
        for name, (columns, _) in schemas.items():
            if name not in existing:
                self.execute(f"CREATE TABLE {self.qualified_schema}.{self._ident(name)} ({columns}) USING DELTA")
                created.append(name)
        return created

    def verify_volume(self, volume_name: str | None = None) -> str:
        inspection = self.inspect_target()
        requested = volume_name or self.config.databricks_volume
        if not requested:
            raise DatabricksConfigurationError("Set DATABRICKS_VOLUME to an existing Unity Catalog volume")
        if not all(ch.isalnum() or ch == "_" for ch in requested):
            raise ValueError("Invalid Unity Catalog volume name")
        if requested != self.config.databricks_volume:
            raise DatabricksConfigurationError("Only the configured project volume ai_documents may be used")
        if requested not in inspection["volumes"]:
            raise DatabricksConfigurationError(f"Volume {requested!r} was not found in {self.qualified_schema}")
        return self.volume_path

    @staticmethod
    def validate_volume_path(path: str, volume_root: str) -> str:
        normalized_root = volume_root.rstrip("/") + "/"
        normalized_path = path.replace("\\", "/")
        if not normalized_path.startswith(normalized_root) or ".." in normalized_path.split("/"):
            raise DatabricksConfigurationError(f"Path must be inside configured project volume {volume_root}")
        return normalized_path

    def upload_jsonl(self, local_path: str, *, relative_path: str = "ingest.jsonl",
                     write_enabled: bool = False, confirmation: str = "") -> str:
        require_write_authorization(write_enabled, confirmation, self.config.databricks_catalog,
                                    self.config.databricks_schema)
        validate_jsonl(local_path)
        volume_path = self.verify_volume()
        safe_relative = relative_path.replace("\\", "/").strip("/")
        if not safe_relative or ".." in safe_relative.split("/"):
            raise ValueError("relative_path must be a safe path inside the verified volume")
        target = self.validate_volume_path(f"{volume_path}/{safe_relative}", volume_path)
        print(f"Write target: {self.config.databricks_catalog}.{self.config.databricks_schema}.{self.config.databricks_volume}")
        print(f"Planned action: upload validated JSONL to {target}")
        with open(local_path, "rb") as stream:
            self.workspace.files.upload(file_path=target, contents=stream, overwrite=False)
        return target
