"""Phase 2 P0 regressions: notebook input path, preflight gate, client preflight."""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from config.settings import Settings
from lakehouse_databricks.client import DatabricksClient, DatabricksConfigurationError
from lakehouse_databricks.validation import TABLE_COLUMNS, validate_input_schema

NOTEBOOK_PATH = Path(__file__).parents[1] / "notebooks" / "lakehouse_setup.py"

EXPORTER_TYPES = {
    "doc_id": "string", "source_name": "string", "source_path": "string",
    "content_sha256": "string", "category": "string", "page_count": "bigint",
    "document_chunk_count": "bigint", "extracted_text": "string",
    "chunk_id": "string", "chunk_index": "bigint", "page_number": "bigint",
    "chunk_text": "string", "model_version": "string", "dimension": "bigint",
    "embedding_id": "string", "embedding": "array<double>", "version_id": "string",
}


def test_validate_input_schema_accepts_exporter_shape_with_optional_fields():
    missing, incompatible = validate_input_schema(EXPORTER_TYPES)
    assert missing == []
    assert incompatible == []


def test_validate_input_schema_flags_bad_optional_field_types():
    bad = EXPORTER_TYPES | {"version_id": "bigint", "document_chunk_count": "string"}
    missing, incompatible = validate_input_schema(bad)
    assert missing == []
    assert any("version_id" in item for item in incompatible)
    assert any("document_chunk_count" in item for item in incompatible)


class FakeColumn:
    def __init__(self, name="col"):
        self.name = name

    def alias(self, name):
        return name

    def cast(self, _kind):
        return self

    def isNull(self):
        return self

    def isNotNull(self):
        return self

    def otherwise(self, _value):
        return self

    def startswith(self, _value):
        return self

    def contains(self, _value):
        return self

    def endswith(self, _value):
        return self

    def rlike(self, _value):
        return self

    def __getitem__(self, _key):
        return self

    __eq__ = __ne__ = __gt__ = __lt__ = __ge__ = __le__ = lambda self, other: FakeColumn()
    __or__ = __and__ = __add__ = __sub__ = lambda self, other: FakeColumn()
    __invert__ = lambda self: FakeColumn()
    __hash__ = object.__hash__


class FakeFunctions:
    def __getattr__(self, _name):
        return lambda *args, **kwargs: FakeColumn()


class FakeGrouped:
    def __init__(self, duplicate=False):
        self.duplicate = duplicate

    def agg(self, *args, **kwargs):
        # The only grouped aggregation whose schema is validated is Gold.
        return FakeFrame(count_value=1, table="ai_docs_gold", agg_result=True)

    def count(self):
        return FakeFrame(count_value=1 if self.duplicate else 0, duplicate=self.duplicate)


def _fields(types):
    return [SimpleNamespace(name=name, dataType=SimpleNamespace(
        simpleString=lambda kind=kind: kind)) for name, kind in types.items()]


class FakeFrame:
    """Minimal Spark DataFrame stand-in: every validation filter finds 0 rows."""

    def __init__(self, *, count_value=1, table=None, agg_result=False, duplicate=False):
        self._count = count_value
        self.duplicate = duplicate
        self._table = table
        self._agg = agg_result
        types = TABLE_COLUMNS[table] if table else EXPORTER_TYPES
        self.schema = SimpleNamespace(fields=_fields(types))

    def count(self):
        return self._count

    def filter(self, *_args, **_kwargs):
        # Validation filters find nothing; a duplicate-count frame keeps its
        # single duplicate group through the count > 1 filter.
        keep = 1 if self.duplicate and self._count == 1 else 0
        return FakeFrame(count_value=keep, table=self._table, duplicate=self.duplicate)

    def limit(self, _n):
        return self

    def withColumn(self, *_args, **_kwargs):
        return self

    def dropDuplicates(self, *_args, **_kwargs):
        return self

    def groupBy(self, *_args, **_kwargs):
        return FakeGrouped(duplicate=self.duplicate)

    def agg(self, *args, **kwargs):
        return FakeFrame(count_value=0, agg_result=True)

    def first(self):
        metrics = {
            "total_records": 1, "unique_documents": 1, "unique_chunks": 1,
            "required_field_failures": 0, "invalid_embedding_count": 0,
            "dimension_failure_count": 0, "normalization_failure_count": 0,
        }
        return SimpleNamespace(asDict=lambda: metrics)

    def select(self, *columns):
        names = {c for c in columns if isinstance(c, str)}
        if "embedding_id" in names:
            return FakeFrame(table="ai_docs_embeddings")
        if "chunk_text" in names:
            return FakeFrame(table="ai_docs_chunks")
        if "extracted_text" in names:
            return FakeFrame(table="ai_docs_silver")
        return FakeFrame(table="ai_docs_bronze")

    def join(self, *_args, **_kwargs):
        return FakeFrame(count_value=0)

    def distinct(self):
        return self

    def __getitem__(self, _key):
        return FakeColumn()


class FakeResult:
    def __init__(self, rows=(), columns=()):
        self.rows = rows
        self.columns = columns

    def collect(self):
        return self.rows


class FakeSpark:
    def __init__(self):
        self.statements = []
        self.conf = self
        self.config = {}
        self.read = self

    def set(self, key, value):
        self.config[key] = value

    def option(self, *_args, **_kwargs):
        return self

    def json(self, _path):
        return FakeFrame()

    def table(self, _name):
        return FakeFrame(count_value=0)

    def sql(self, statement):
        self.statements.append(statement)
        if statement == "SHOW CATALOGS":
            return FakeResult(rows=(("tricodingdaily",),))
        if statement.startswith("SHOW SCHEMAS"):
            return FakeResult(rows=(("lakehouse_ai",),))
        if statement.startswith("SHOW VOLUMES"):
            return FakeResult(rows=(("lakehouse_ai", "landing"),),
                              columns=("database", "volumeName"))
        if statement.startswith("SHOW TABLES"):
            return FakeResult()
        raise AssertionError(f"Unexpected SQL: {statement}")


class FakeWidgets:
    def __init__(self, values):
        self.values = dict(values)

    def text(self, name, default, _label):
        self.values.setdefault(name, default)

    def dropdown(self, name, default, _choices, _label):
        self.values.setdefault(name, default)

    def get(self, name):
        return self.values[name]


def execute_notebook(monkeypatch, widget_values):
    fake_f = FakeFunctions()
    pyspark_sql = ModuleType("pyspark.sql")
    pyspark_sql.functions = fake_f
    pyspark_sql.DataFrame = object
    monkeypatch.setitem(sys.modules, "pyspark.sql", pyspark_sql)
    monkeypatch.setitem(sys.modules, "pyspark.sql.functions", fake_f)
    from lakehouse_databricks import reporting

    monkeypatch.setattr(reporting, "F", fake_f)
    namespace = {
        "spark": FakeSpark(),
        "dbutils": SimpleNamespace(widgets=FakeWidgets(widget_values)),
        "__file__": str(NOTEBOOK_PATH),
    }
    output = StringIO()
    with redirect_stdout(output):
        exec(compile(  # noqa: S102 - notebook under test, fake Spark only
            NOTEBOOK_PATH.read_text(encoding="utf-8"), str(NOTEBOOK_PATH), "exec"),
             namespace)
    return namespace, output.getvalue()


def test_notebook_inspection_executes_exporter_shaped_input(monkeypatch):
    """Regression for P0-1: optional exporter fields must not crash validation."""
    namespace, output = execute_notebook(monkeypatch, {
        "input_path": "/Volumes/tricodingdaily/lakehouse_ai/landing/ingest.jsonl",
        "execute_writes": "false", "write_confirmation": "",
    })
    assert namespace["authorized"] is False
    assert namespace["preflight_errors"] == []
    assert set(namespace["sources"]) == set(TABLE_COLUMNS)
    assert namespace["source_counts"] == {table: 1 for table in TABLE_COLUMNS}
    assert "Target preflight: PASS" in output
    assert "INSPECTION ONLY" in output
    assert all(s.startswith("SHOW ") for s in namespace["spark"].statements)


def test_notebook_rejects_glob_input_path(monkeypatch):
    with pytest.raises(ValueError, match="single .jsonl file"):
        execute_notebook(monkeypatch, {
            "input_path": "/Volumes/tricodingdaily/lakehouse_ai/landing/*.jsonl",
            "execute_writes": "false", "write_confirmation": "",
        })


def test_notebook_preflight_gate_runs_before_any_create_or_merge():
    source = NOTEBOOK_PATH.read_text(encoding="utf-8")
    gate = source.index("if preflight_errors:")
    assert gate < source.index("CREATE TABLE")
    assert gate < source.index("merge_source(table, sources[table])")
    assert "no CREATE or MERGE" in source


class DirtyFrame(FakeFrame):
    def __init__(self, *, duplicate=False, orphan=False):
        super().__init__(count_value=2, duplicate=duplicate)
        self.orphan = orphan

    def join(self, *_args, **_kwargs):
        return FakeFrame(count_value=1 if self.orphan else 0)

    def select(self, *columns):
        return self


def test_notebook_preflight_detects_duplicates_and_orphans(monkeypatch):
    namespace, _ = execute_notebook(monkeypatch, {
        "input_path": "", "execute_writes": "false", "write_confirmation": "",
    })
    frames = {
        "workspace.lakehouse_ai.ai_docs_bronze": DirtyFrame(),
        "workspace.lakehouse_ai.ai_docs_silver": DirtyFrame(duplicate=True, orphan=True),
    }

    class Session:
        def sql(self, statement):
            assert statement.startswith("DESCRIBE DETAIL")
            return FakeResult(rows=(("delta",),))

        def table(self, name):
            return frames[name]

    errors = namespace["target_preflight_errors"](
        Session(), "workspace", "lakehouse_ai", {"ai_docs_bronze", "ai_docs_silver"})
    assert any("duplicate merge key" in e for e in errors)
    assert any("orphan" in e for e in errors)


class FakeWorkspace:
    """Statement-execution fake covering inspect + preflight SQL."""

    def __init__(self, *, existing=(), counts=None, duplicates=None, orphans=0):
        self.existing = set(existing)
        self.counts = counts or {}
        self.duplicates = duplicates or {}
        self.orphans = orphans
        self.statements = []
        self.mutations = []
        self.statement_execution = self

    def _table_in(self, sql):
        for name in TABLE_COLUMNS:
            if f"`{name}`" in sql:
                return name
        return None

    def execute_statement(self, **kwargs):
        sql = kwargs["statement"]
        self.statements.append(sql)
        if sql == "SHOW CATALOGS":
            rows, columns = [("tricodingdaily",)], ["catalog"]
        elif sql.startswith("SHOW SCHEMAS"):
            rows, columns = [("lakehouse_ai",)], ["databaseName"]
        elif sql.startswith("SHOW TABLES"):
            rows = [("tricodingdaily", n, False) for n in self.existing]
            columns = ["database", "tableName", "isTemporary"]
        elif sql.startswith("DESCRIBE TABLE"):
            table = self._table_in(sql)
            rows = [(n, k, "") for n, k in TABLE_COLUMNS[table].items()]
            columns = ["col_name", "data_type", "comment"]
        elif sql.startswith("SHOW VOLUMES"):
            rows, columns = [["lakehouse_ai", "landing"]], ["database", "volumeName"]
        elif "LEFT JOIN" in sql:
            rows, columns = [[self.orphans]], ["count"]
        elif "SUM(cnt - 1)" in sql:
            rows, columns = [[self.duplicates.get(self._table_in(sql), 0)]], ["duplicates"]
        elif sql.startswith("SELECT COUNT(*), COUNT_IF"):
            rows = [list(self.counts.get(self._table_in(sql), (0, 0, 0)))]
            columns = ["rows", "nulls", "empties"]
        else:
            self.mutations.append(sql)
            rows, columns = [], []
        return SimpleNamespace(
            statement_id="1", status=SimpleNamespace(state="SUCCEEDED"),
            result=SimpleNamespace(data_array=rows),
            manifest=SimpleNamespace(schema=SimpleNamespace(
                columns=[SimpleNamespace(name=c) for c in columns])))


def make_client(fake):
    settings = Settings(databricks_warehouse_id="warehouse",
                        databricks_catalog="tricodingdaily", databricks_schema="lakehouse_ai",
                        databricks_volume="landing")
    return DatabricksClient(settings, workspace_client=fake)


def test_preflight_missing_tables_are_create_ok_not_blocked():
    report = make_client(FakeWorkspace()).preflight_tables()
    assert report["status"] == "READY"
    assert all(item["status"] == "CREATE_OK" for item in report["tables"].values())
    assert len(report["relationships"]) == 4


def test_preflight_dirty_existing_table_blocks_with_relationships():
    fake = FakeWorkspace(
        existing=set(TABLE_COLUMNS),
        counts={"ai_docs_chunks": (3, 1, 0)},
        duplicates={"ai_docs_chunks": 2},
        orphans=1,
    )
    report = make_client(fake).preflight_tables()
    assert report["status"] == "BLOCKED"
    chunks = report["tables"]["ai_docs_chunks"]
    assert chunks["status"] == "BLOCKED"
    assert chunks["null_key_count"] == 1
    assert chunks["duplicate_key_count"] == 2
    assert any(r["orphan_count"] == 1 for r in report["relationships"])
    assert not fake.mutations


def test_create_missing_tables_aborts_on_dirty_preflight_without_ddl(tmp_path):
    record = {"doc_id": "doc-1", "source_name": "sample.pdf", "source_path": "sample.pdf",
              "content_sha256": "a" * 64, "category": "test", "page_count": 1,
              "extracted_text": "text", "chunk_id": "chunk-1", "chunk_index": 0,
              "page_number": 1, "chunk_text": "text", "model_version": "model",
              "dimension": 384, "embedding": [1.0] + [0.0] * 383}
    path = tmp_path / "valid.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    fake = FakeWorkspace(existing={"ai_docs_chunks"},
                         counts={"ai_docs_chunks": (2, 0, 0)},
                         duplicates={"ai_docs_chunks": 1})
    with pytest.raises(DatabricksConfigurationError, match="preflight blocked"):
        make_client(fake).create_missing_tables(
            input_path=path, write_enabled=True, confirmation="WRITE tricodingdaily.lakehouse_ai")
    assert not fake.mutations
