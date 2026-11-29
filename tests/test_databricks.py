from types import SimpleNamespace

import pytest

from config.settings import Settings
from databricks.client import DatabricksClient, DatabricksConfigurationError


class FakeWorkspace:
    def __init__(self, *, existing=(), mismatch=False):
        self.created = []
        self.existing = set(existing)
        self.mismatch = mismatch
        self.statement_execution = self

    def execute_statement(self, **kwargs):
        sql = kwargs["statement"]
        if sql.startswith("SHOW TABLES"):
            rows = [("workspace", name, False) for name in self.existing]
            columns = ["database", "tableName", "isTemporary"]
        elif sql.startswith("DESCRIBE TABLE"):
            names = ["doc_id", "chunk_id", "chunk_index", "page_number", "chunk_text", "category", "source_name"]
            if self.mismatch:
                names.remove("chunk_text")
            rows, columns = [(name, "STRING", "") for name in names], ["col_name", "data_type", "comment"]
        elif sql.startswith("SHOW VOLUMES"):
            rows, columns = [("workspace", "default", "uploads", "", "")], ["catalog_name", "schema_name", "name", "comment", "storage_location"]
        else:
            self.created.append(sql)
            rows, columns = [], []
        return SimpleNamespace(statement_id="1", status=SimpleNamespace(state="SUCCEEDED"),
                               result=SimpleNamespace(data_array=rows),
                               manifest=SimpleNamespace(schema=SimpleNamespace(columns=[SimpleNamespace(name=x) for x in columns])))


def make_settings():
    return Settings(databricks_warehouse_id="warehouse", databricks_catalog="workspace", databricks_schema="default")


def test_configured_target_is_workspace_default_and_existing_tables_skipped():
    fake = FakeWorkspace(existing={"ai_docs_chunks"})
    client = DatabricksClient(make_settings(), workspace_client=fake)
    assert client.qualified_schema == "`workspace`.`default`"
    created = client.create_missing_tables()
    assert "ai_docs_chunks" not in created
    assert all("ai_docs_chunks" not in sql for sql in fake.created)
    assert len(created) == 4


def test_existing_schema_mismatch_stops_before_creation():
    fake = FakeWorkspace(existing={"ai_docs_chunks"}, mismatch=True)
    client = DatabricksClient(make_settings(), workspace_client=fake)
    with pytest.raises(DatabricksConfigurationError, match="missing required columns"):
        client.create_missing_tables()
    assert not fake.created


def test_volume_name_is_verified_against_catalog_schema():
    client = DatabricksClient(make_settings(), workspace_client=FakeWorkspace())
    assert client.verify_volume("uploads") == "/Volumes/workspace/default/uploads"
    with pytest.raises(DatabricksConfigurationError, match="was not found"):
        client.verify_volume("unknown")


def test_workspace_warehouse_is_required_before_client_creation():
    with pytest.raises(DatabricksConfigurationError, match="DATABRICKS_WAREHOUSE_ID"):
        DatabricksClient(Settings())


def test_identifier_validation_blocks_sql_injection():
    with pytest.raises(ValueError, match="Invalid SQL identifier"):
        DatabricksClient._ident("default; DROP TABLE anything")
