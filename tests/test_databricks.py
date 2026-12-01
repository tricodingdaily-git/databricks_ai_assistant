import json
from types import SimpleNamespace

import pytest

from config.settings import Settings
from databricks.client import DatabricksClient, DatabricksConfigurationError
from databricks.validation import (
    InputValidationError,
    TABLE_COLUMNS,
    validate_existing_table_schema,
    validate_jsonl,
)


class FakeWorkspace:
    def __init__(self, *, existing=(), mismatch=False, catalog=True, schema=True, volume=True):
        self.mutations = []
        self.statements = []
        self.existing = set(existing)
        self.mismatch = mismatch
        self.extra_column = False
        self.missing_column = False
        self.has_catalog, self.has_schema, self.has_volume = catalog, schema, volume
        self.statement_execution = self

    def execute_statement(self, **kwargs):
        sql = kwargs["statement"]
        self.statements.append(sql)
        if sql == "SHOW CATALOGS":
            rows, columns = ([('workspace',)] if self.has_catalog else []), ["catalog"]
        elif sql.startswith("SHOW SCHEMAS"):
            rows, columns = ([('ai_agent',)] if self.has_schema else []), ["databaseName"]
        elif sql.startswith("SHOW TABLES"):
            rows = [("workspace", name, False) for name in self.existing]
            columns = ["database", "tableName", "isTemporary"]
        elif sql.startswith("DESCRIBE TABLE"):
            table = sql.rsplit("`", 2)[1]
            types = TABLE_COLUMNS[table].copy()
            if self.mismatch and table == "ai_docs_chunks":
                types["chunk_text"] = "int"
            if self.extra_column and table == "ai_docs_chunks":
                types["unexpected_field"] = "string"
            if self.missing_column and table == "ai_docs_chunks":
                del types["chunk_text"]
            rows = [(name, kind, "") for name, kind in types.items()]
            columns = ["col_name", "data_type", "comment"]
        elif sql.startswith("SHOW VOLUMES"):
            rows, columns = ([('workspace', 'ai_agent', 'ai_documents', '', '')] if self.has_volume else []), ["catalog_name", "schema_name", "name", "comment", "storage_location"]
        else:
            self.mutations.append(sql)
            rows, columns = [], []
        return SimpleNamespace(statement_id="1", status=SimpleNamespace(state="SUCCEEDED"),
                               result=SimpleNamespace(data_array=rows),
                               manifest=SimpleNamespace(schema=SimpleNamespace(columns=[SimpleNamespace(name=x) for x in columns])))


def make_settings():
    return Settings(databricks_warehouse_id="warehouse", databricks_catalog="workspace",
                    databricks_schema="ai_agent", databricks_volume="ai_documents")


def test_inspection_default_is_read_only_and_reports_isolated_target():
    fake = FakeWorkspace(existing={"ai_docs_chunks"})
    client = DatabricksClient(make_settings(), workspace_client=fake)
    result = client.inspect_target()
    assert client.qualified_schema == "`workspace`.`ai_agent`"
    assert result["volume_path"] == "/Volumes/workspace/ai_agent/ai_documents"
    assert result["project_tables"]["ai_docs_chunks"] is True
    assert not fake.mutations
    with pytest.raises(PermissionError, match="Writes are disabled"):
        client.create_missing_tables()
    assert not fake.mutations


@pytest.mark.parametrize("schema_issue,match", [
    ("mismatch", "incompatible"),
    ("extra_column", r"unexpected=\['unexpected_field'\]"),
    ("missing_column", r"missing=\['chunk_text'\]"),
])
def test_existing_schema_mismatch_stops_before_any_ddl(tmp_path, schema_issue, match):
    fake = FakeWorkspace(existing={"ai_docs_chunks"})
    setattr(fake, schema_issue, True)
    client = DatabricksClient(make_settings(), workspace_client=fake)
    path = tmp_path / "valid.jsonl"
    write_jsonl(path, [valid_record()])
    with pytest.raises(ValueError, match=f"schema mismatch.*{match}"):
        client.create_missing_tables(input_path=path, write_enabled=True,
                                     confirmation="WRITE workspace.ai_agent")
    assert not fake.mutations


def test_wrong_volume_name_is_rejected():
    client = DatabricksClient(make_settings(), workspace_client=FakeWorkspace())
    with pytest.raises(DatabricksConfigurationError, match="Only the configured project volume"):
        client.verify_volume("uploads")


@pytest.mark.parametrize("key,value", [("databricks_catalog", "project1"),
                                        ("databricks_schema", "default"),
                                        ("databricks_volume", "uploads")])
def test_wrong_configured_target_is_rejected(key, value):
    values = {key: value, "databricks_warehouse_id": "warehouse"}
    with pytest.raises(DatabricksConfigurationError, match="fixed to catalog workspace"):
        DatabricksClient(Settings(**values), workspace_client=FakeWorkspace())


@pytest.mark.parametrize("resource,message", [("catalog", "catalog .* was not found"),
                                               ("schema", "schema .* was not found"),
                                               ("volume", "volume .* was not found")])
def test_missing_preflight_resource_fails_without_mutation(resource, message):
    fake = FakeWorkspace(**{resource: False})
    client = DatabricksClient(make_settings(), workspace_client=fake)
    with pytest.raises(DatabricksConfigurationError, match=message):
        client.inspect_target()
    assert not fake.mutations


def test_workspace_warehouse_is_required_before_client_creation():
    with pytest.raises(DatabricksConfigurationError, match="DATABRICKS_WAREHOUSE_ID"):
        DatabricksClient(Settings())


def test_identifier_validation_blocks_sql_injection():
    with pytest.raises(ValueError, match="Invalid SQL identifier"):
        DatabricksClient._ident("default; DROP TABLE anything")


def valid_record():
    return {"doc_id": "doc-1", "source_name": "sample.pdf", "source_path": "sample.pdf",
            "content_sha256": "abc", "category": "test", "page_count": 1,
            "extracted_text": "text", "chunk_id": "chunk-1", "chunk_index": 0,
            "page_number": 1, "chunk_text": "text", "model_version": "model",
            "dimension": 384, "embedding": [1.0] + [0.0] * 383}


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


def test_jsonl_accepts_multiple_chunks_for_same_consistent_document(tmp_path):
    first = valid_record()
    second = valid_record() | {"chunk_id": "chunk-2", "chunk_index": 1}
    path = tmp_path / "input.jsonl"
    write_jsonl(path, [first, second])
    assert len(validate_jsonl(path)) == 2


@pytest.mark.parametrize("change,match", [
    (lambda r: r.pop("doc_id"), "missing required fields"),
    (lambda r: r.update(chunk_text="  "), "chunk_text must be non-empty"),
    (lambda r: r.update(doc_id=None), "field 'doc_id' must be str"),
    (lambda r: r.update(chunk_id=""), "chunk_id must be non-empty"),
    (lambda r: r.update(embedding=None), "field 'embedding' must be list"),
    (lambda r: r.update(embedding=[1.0]), "dimension must be exactly 384"),
    (lambda r: r.update(embedding=[float('nan')] + [0.0] * 383), "finite"),
    (lambda r: r.update(embedding=[float('inf')] + [0.0] * 383), "finite"),
    (lambda r: r.update(embedding=[0.0] * 384), "normalized"),
    (lambda r: r.update(dimension=383), "dimension must be exactly 384"),
])
def test_invalid_jsonl_fields_and_embeddings_rejected(tmp_path, change, match):
    record = valid_record()
    change(record)
    path = tmp_path / "invalid.jsonl"
    write_jsonl(path, [record])
    with pytest.raises(InputValidationError, match=match):
        validate_jsonl(path)


def test_empty_and_malformed_jsonl_rejected(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(InputValidationError, match="no records"):
        validate_jsonl(empty)
    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text("{bad json}\n", encoding="utf-8")
    with pytest.raises(InputValidationError, match="malformed JSON"):
        validate_jsonl(malformed)


def test_duplicate_chunk_merge_key_rejected(tmp_path):
    path = tmp_path / "duplicate.jsonl"
    write_jsonl(path, [valid_record(), valid_record()])
    with pytest.raises(InputValidationError, match="duplicate chunk_id"):
        validate_jsonl(path)


def test_existing_target_table_incompatible_types_rejected():
    columns = [(name, kind) for name, kind in TABLE_COLUMNS["ai_docs_chunks"].items()]
    columns = [(name, "int" if name == "chunk_text" else kind) for name, kind in columns]
    with pytest.raises(ValueError, match="chunk_text: expected string, found int"):
        validate_existing_table_schema("ai_docs_chunks", columns)


def test_existing_target_table_rejects_unexpected_column():
    columns = list(TABLE_COLUMNS["ai_docs_chunks"].items()) + [("unexpected_field", "string")]
    with pytest.raises(ValueError, match=r"unexpected=\['unexpected_field'\]"):
        validate_existing_table_schema("ai_docs_chunks", columns)


def test_existing_target_table_rejects_missing_column():
    columns = [(name, kind) for name, kind in TABLE_COLUMNS["ai_docs_chunks"].items()
               if name != "chunk_text"]
    with pytest.raises(ValueError, match=r"missing=\['chunk_text'\]"):
        validate_existing_table_schema("ai_docs_chunks", columns)


@pytest.mark.parametrize("actual,compatible", [
    ("array<float>", True),
    ("array<double>", False),
    ("array<int>", False),
    ("array<bigint>", False),
])
def test_embedding_target_array_type_compatibility(actual, compatible):
    from databricks.validation import compatible_type

    assert compatible_type("array<float>", actual) is compatible


def test_failed_jsonl_validation_happens_before_any_workspace_mutation(tmp_path):
    bad = valid_record() | {"embedding": [0.0] * 384}
    path = tmp_path / "bad.jsonl"
    write_jsonl(path, [bad])
    fake = FakeWorkspace()
    client = DatabricksClient(make_settings(), workspace_client=fake)
    with pytest.raises(InputValidationError, match="normalized"):
        client.upload_jsonl(str(path), write_enabled=True, confirmation="WRITE workspace.ai_agent")
    assert not fake.mutations
    assert not fake.statements


def test_volume_path_must_stay_inside_configured_root():
    root = "/Volumes/workspace/ai_agent/ai_documents"
    assert DatabricksClient.validate_volume_path(root + "/ingest.jsonl", root) == root + "/ingest.jsonl"
    for path in ("/Volumes/workspace/default/ai_documents/a.jsonl",
                 root + "/../other/a.jsonl", root + "-other/a.jsonl"):
        with pytest.raises(DatabricksConfigurationError, match="inside configured project volume"):
            DatabricksClient.validate_volume_path(path, root)
