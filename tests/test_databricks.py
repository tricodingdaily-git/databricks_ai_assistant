import json
import hashlib
from types import SimpleNamespace

import pytest
from databricks.sdk.service.sql import ExecuteStatementRequestOnWaitTimeout

from config.settings import Settings
from lakehouse_databricks.client import DatabricksClient, DatabricksConfigurationError
from lakehouse_databricks.validation import (
    InputValidationError,
    MERGE_KEYS,
    TABLE_COLUMNS,
    validate_existing_table_schema,
    validate_jsonl,
    validate_source_merge_key_uniqueness,
    validate_source_schema,
)


class FakeWorkspace:
    def __init__(self, *, existing=(), mismatch=False, catalog=True, schema=True, volume=True,
                 volume_columns=None, volume_rows=None):
        self.mutations = []
        self.statements = []
        self.requests = []
        self.existing = set(existing)
        self.mismatch = mismatch
        self.extra_column = False
        self.missing_column = False
        self.has_catalog, self.has_schema, self.has_volume = catalog, schema, volume
        self.volume_columns = ["database", "volumeName"] if volume_columns is None else volume_columns
        self.volume_rows = volume_rows
        self.statement_execution = self

    def execute_statement(self, **kwargs):
        self.requests.append(kwargs)
        sql = kwargs["statement"]
        self.statements.append(sql)
        if sql == "SHOW CATALOGS":
            rows, columns = ([('tricodingdaily',)] if self.has_catalog else []), ["catalog"]
        elif sql.startswith("SHOW SCHEMAS"):
            rows, columns = ([('lakehouse_ai',)] if self.has_schema else []), ["databaseName"]
        elif sql.startswith("SHOW TABLES"):
            rows = [("tricodingdaily", name, False) for name in self.existing]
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
            rows = self.volume_rows
            if rows is None:
                rows = [["lakehouse_ai", "landing"]] if self.has_volume else []
            columns = self.volume_columns
        else:
            self.mutations.append(sql)
            rows, columns = [], []
        return SimpleNamespace(statement_id="1", status=SimpleNamespace(state="SUCCEEDED"),
                               result=SimpleNamespace(data_array=rows),
                               manifest=SimpleNamespace(schema=SimpleNamespace(columns=[SimpleNamespace(name=x) for x in columns])))


def make_settings():
    return Settings(databricks_warehouse_id="warehouse", databricks_catalog="tricodingdaily",
                    databricks_schema="lakehouse_ai", databricks_volume="landing")


def test_inspection_default_is_read_only_and_reports_isolated_target():
    fake = FakeWorkspace(existing={"ai_docs_chunks"})
    client = DatabricksClient(make_settings(), workspace_client=fake)
    result = client.inspect_target()
    assert client.qualified_schema == "`tricodingdaily`.`lakehouse_ai`"
    assert result["volume_path"] == "/Volumes/tricodingdaily/lakehouse_ai/landing"
    assert result["project_tables"]["ai_docs_chunks"] is True
    assert not fake.mutations
    with pytest.raises(PermissionError, match="Writes are disabled"):
        client.create_missing_tables()
    assert not fake.mutations


def test_execute_statement_passes_sdk_wait_timeout_enum():
    fake = FakeWorkspace()
    client = DatabricksClient(make_settings(), workspace_client=fake)

    client.execute("SHOW CATALOGS")

    assert fake.requests[0]["on_wait_timeout"] is ExecuteStatementRequestOnWaitTimeout.CONTINUE
    assert not isinstance(fake.requests[0]["on_wait_timeout"], str)


@pytest.mark.parametrize("columns", [
    ["database", "volumeName"],
    ["DATABASE", "VOLUMENAME"],
])
def test_inspection_finds_volume_from_two_column_show_volumes_result(columns):
    fake = FakeWorkspace(volume_columns=columns, volume_rows=[["lakehouse_ai", "landing"]])
    result = DatabricksClient(make_settings(), workspace_client=fake).inspect_target()

    assert result["volumes"] == ["landing"]
    assert result["volume_path"] == "/Volumes/tricodingdaily/lakehouse_ai/landing"


def test_inspection_preserves_legacy_named_volume_result_shape():
    fake = FakeWorkspace(
        volume_columns=["catalog_name", "schema_name", "name", "comment", "storage_location"],
        volume_rows=[["workspace", "lakehouse_ai", "landing", "", ""]],
    )

    assert DatabricksClient(make_settings(), workspace_client=fake).inspect_target()["volumes"] == ["landing"]


def test_inspection_reports_different_volume_as_missing():
    fake = FakeWorkspace(volume_rows=[["lakehouse_ai", "another_volume"]])

    with pytest.raises(DatabricksConfigurationError, match="volume 'landing' was not found"):
        DatabricksClient(make_settings(), workspace_client=fake).inspect_target()


def test_inspection_reports_empty_volume_result_as_missing():
    fake = FakeWorkspace(volume=False)

    with pytest.raises(DatabricksConfigurationError, match="volume 'landing' was not found"):
        DatabricksClient(make_settings(), workspace_client=fake).inspect_target()


def test_inspection_rejects_unexpected_volume_result_schema():
    fake = FakeWorkspace(volume_columns=["first", "second"],
                         volume_rows=[["lakehouse_ai", "landing"]])

    with pytest.raises(DatabricksConfigurationError, match="Unexpected SHOW VOLUMES result schema"):
        DatabricksClient(make_settings(), workspace_client=fake).inspect_target()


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
                                     confirmation="WRITE tricodingdaily.lakehouse_ai")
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
    with pytest.raises(DatabricksConfigurationError, match="fixed to catalog tricodingdaily"):
        DatabricksClient(Settings(**values), workspace_client=FakeWorkspace())


def test_legacy_workspace_ai_agent_target_is_rejected():
    settings = Settings(databricks_warehouse_id="warehouse", databricks_catalog="workspace",
                        databricks_schema="ai_agent", databricks_volume="ai_documents")
    with pytest.raises(DatabricksConfigurationError, match="fixed to catalog tricodingdaily"):
        DatabricksClient(settings, workspace_client=FakeWorkspace())


def test_default_target_is_tricodingdaily_lakehouse_ai():
    settings = Settings()
    assert (settings.databricks_catalog, settings.databricks_schema,
            settings.databricks_volume) == ("tricodingdaily", "lakehouse_ai", "landing")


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
            "content_sha256": "a" * 64, "category": "test", "page_count": 1,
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
    validated = validate_jsonl(path)
    assert len(validated) == 2
    assert len({row["version_id"] for row in validated}) == 1
    assert len({row["embedding_id"] for row in validated}) == 2


def test_hybrid_jsonl_identity_and_legacy_compatibility(tmp_path):
    legacy = valid_record()
    path = tmp_path / "input.jsonl"
    write_jsonl(path, [legacy])
    old = validate_jsonl(path)[0]
    assert old["version_id"] == hashlib.sha256(f"doc-1:{legacy['content_sha256']}".encode()).hexdigest()

    current = valid_record() | {"source_path": "folder/sample.pdf"}
    current["doc_id"] = hashlib.sha256(current["source_path"].encode()).hexdigest()
    current["version_id"] = hashlib.sha256(f"{current['doc_id']}:{current['content_sha256']}".encode()).hexdigest()
    current["document_chunk_count"] = 1
    current["chunk_id"] = hashlib.sha256(
        f"{current['doc_id']}:{current['version_id']}:{current['page_number']}:{current['chunk_index']}:{current['chunk_text']}".encode()
    ).hexdigest()
    current["embedding_id"] = hashlib.sha256(f"{current['chunk_id']}:{current['model_version']}".encode()).hexdigest()
    write_jsonl(path, [current])
    assert validate_jsonl(path)[0]["version_id"] == current["version_id"]


def test_jsonl_allows_nullable_category(tmp_path):
    record = valid_record() | {"category": None}
    path = tmp_path / "nullable-category.jsonl"
    write_jsonl(path, [record])
    assert validate_jsonl(path)[0]["category"] is None


def test_versioned_jsonl_manifest_detects_truncated_chunk_batch(tmp_path):
    base = valid_record() | {"source_path": "namespace/document.pdf", "document_chunk_count": 2}
    base["doc_id"] = hashlib.sha256(base["source_path"].encode()).hexdigest()
    base["version_id"] = hashlib.sha256(f"{base['doc_id']}:{base['content_sha256']}".encode()).hexdigest()
    records = []
    for index, chunk_text in enumerate(("first chunk", "second chunk")):
        record = base | {"chunk_index": index, "chunk_text": chunk_text}
        record["chunk_id"] = hashlib.sha256(
            f"{record['doc_id']}:{record['version_id']}:{record['page_number']}:{index}:{chunk_text}".encode()
        ).hexdigest()
        record["embedding_id"] = hashlib.sha256(
            f"{record['chunk_id']}:{record['model_version']}".encode()).hexdigest()
        records.append(record)
    path = tmp_path / "complete.jsonl"
    write_jsonl(path, records)
    assert len(validate_jsonl(path)) == 2
    write_jsonl(path, records[:1])
    with pytest.raises(InputValidationError, match="incomplete.*expected 2 chunks, found 1"):
        validate_jsonl(path)


@pytest.mark.parametrize("source_path", ["Namespace/document.pdf", "namespace\\document.pdf"])
def test_versioned_jsonl_rejects_noncanonical_path_spellings(tmp_path, source_path):
    record = valid_record() | {"source_path": "namespace/document.pdf", "document_chunk_count": 1}
    record["doc_id"] = hashlib.sha256(record["source_path"].encode()).hexdigest()
    record["version_id"] = hashlib.sha256(f"{record['doc_id']}:{record['content_sha256']}".encode()).hexdigest()
    record["chunk_id"] = hashlib.sha256(
        f"{record['doc_id']}:{record['version_id']}:{record['page_number']}:{record['chunk_index']}:{record['chunk_text']}".encode()
    ).hexdigest()
    record["embedding_id"] = hashlib.sha256(f"{record['chunk_id']}:{record['model_version']}".encode()).hexdigest()
    record["source_path"] = source_path
    path = tmp_path / "noncanonical.jsonl"
    write_jsonl(path, [record])
    with pytest.raises(InputValidationError, match="canonical logical path"):
        validate_jsonl(path)


def test_five_table_keys_preserve_document_and_model_versions():
    assert MERGE_KEYS == {
        "ai_docs_bronze": "version_id", "ai_docs_silver": "version_id",
        "ai_docs_chunks": "chunk_id", "ai_docs_embeddings": "embedding_id",
        "ai_docs_gold": "doc_id",
    }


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
    from lakehouse_databricks.validation import compatible_type

    assert compatible_type("array<float>", actual) is compatible


def test_failed_jsonl_validation_happens_before_any_workspace_mutation(tmp_path):
    bad = valid_record() | {"embedding": [0.0] * 384}
    path = tmp_path / "bad.jsonl"
    write_jsonl(path, [bad])
    fake = FakeWorkspace()
    client = DatabricksClient(make_settings(), workspace_client=fake)
    with pytest.raises(InputValidationError, match="normalized"):
        client.upload_jsonl(str(path), write_enabled=True, confirmation="WRITE tricodingdaily.lakehouse_ai")
    assert not fake.mutations
    assert not fake.statements


def test_volume_path_must_stay_inside_configured_root():
    root = "/Volumes/tricodingdaily/lakehouse_ai/landing"
    assert DatabricksClient.validate_volume_path(root + "/ingest.jsonl", root) == root + "/ingest.jsonl"
    for path in ("/Volumes/tricodingdaily/default/landing/a.jsonl",
                 root + "/../other/a.jsonl", root + "-other/a.jsonl"):
        with pytest.raises(DatabricksConfigurationError, match="inside configured project volume"):
            DatabricksClient.validate_volume_path(path, root)


def source_columns(table):
    return list(TABLE_COLUMNS[table].items())


def test_embedding_source_requires_explicit_embedding_column_name():
    columns = source_columns("ai_docs_embeddings")
    columns[-1] = ("CAST(embedding AS ARRAY<FLOAT>)", "array<float>")
    with pytest.raises(ValueError, match=r"Source ai_docs_embeddings schema mismatch.*embedding"):
        validate_source_schema("ai_docs_embeddings", columns, MERGE_KEYS["ai_docs_embeddings"])


def test_gold_chunk_count_is_bigint_and_source_accepts_long_type():
    assert TABLE_COLUMNS["ai_docs_gold"]["chunk_count"] == "bigint"
    validate_source_schema("ai_docs_gold", source_columns("ai_docs_gold"), MERGE_KEYS["ai_docs_gold"])
    int_count = [(name, "int" if name == "chunk_count" else kind)
                 for name, kind in source_columns("ai_docs_gold")]
    with pytest.raises(ValueError, match=r"chunk_count: expected bigint, found int"):
        validate_source_schema("ai_docs_gold", int_count, MERGE_KEYS["ai_docs_gold"])


def test_source_schema_rejects_missing_columns():
    columns = [column for column in source_columns("ai_docs_chunks") if column[0] != "chunk_text"]
    with pytest.raises(ValueError, match=r"Source ai_docs_chunks schema mismatch.*missing=\['chunk_text'\]"):
        validate_source_schema("ai_docs_chunks", columns, MERGE_KEYS["ai_docs_chunks"])


def test_source_schema_rejects_unexpected_columns():
    columns = source_columns("ai_docs_chunks") + [("unexpected", "string")]
    with pytest.raises(ValueError, match=r"Source ai_docs_chunks schema mismatch.*unexpected=\['unexpected'\]"):
        validate_source_schema("ai_docs_chunks", columns, MERGE_KEYS["ai_docs_chunks"])


def test_source_schema_rejects_incompatible_types():
    columns = [(name, "int" if name == "chunk_text" else kind)
               for name, kind in source_columns("ai_docs_chunks")]
    with pytest.raises(ValueError, match=r"chunk_text: expected string, found int"):
        validate_source_schema("ai_docs_chunks", columns, MERGE_KEYS["ai_docs_chunks"])


def test_source_schema_rejects_missing_merge_key():
    columns = [column for column in source_columns("ai_docs_chunks") if column[0] != "chunk_id"]
    with pytest.raises(ValueError, match=r"missing=\['chunk_id'\]"):
        validate_source_schema("ai_docs_chunks", columns, MERGE_KEYS["ai_docs_chunks"])


def test_source_schema_requires_expected_merge_key():
    with pytest.raises(ValueError, match="must use merge key 'chunk_id'"):
        validate_source_schema("ai_docs_chunks", source_columns("ai_docs_chunks"), "doc_id")


def test_source_merge_key_uniqueness_rejects_duplicates():
    with pytest.raises(ValueError, match="duplicate MERGE key chunk_id"):
        validate_source_merge_key_uniqueness("ai_docs_chunks", "chunk_id", duplicate_count=1)
