import ast
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pytest


NOTEBOOK_PATH = Path(__file__).parents[1] / "notebooks" / "lakehouse_setup.py"


class FakeResult:
    def __init__(self, rows=(), columns=()):
        self.rows = rows
        self.columns = columns

    def collect(self):
        return self.rows


class FakeSpark:
    def __init__(self, volume_columns=("database", "volumeName"), volume_rows=(("lakehouse_ai", "landing"),)):
        self.volume_columns = volume_columns
        self.volume_rows = volume_rows
        self.statements = []
        self.conf = self
        self.config = {}

    def set(self, key, value):
        self.config[key] = value

    def sql(self, statement):
        self.statements.append(statement)
        if statement == "SHOW CATALOGS":
            return FakeResult(rows=(("tricodingdaily",),))
        if statement.startswith("SHOW SCHEMAS"):
            return FakeResult(rows=(("lakehouse_ai",),))
        if statement.startswith("SHOW VOLUMES"):
            return FakeResult(rows=self.volume_rows, columns=self.volume_columns)
        if statement.startswith("SHOW TABLES"):
            return FakeResult()
        raise AssertionError(f"Unexpected SQL in inspection-only test: {statement}")


class FakeWidgets:
    def __init__(self, overrides=None):
        self.values = dict(overrides or {})

    def text(self, name, default, _label):
        self.values.setdefault(name, default)

    def dropdown(self, name, default, _choices, _label):
        self.values.setdefault(name, default)

    def get(self, name):
        return self.values[name]


class FakeDbutils:
    def __init__(self, overrides=None):
        self.widgets = FakeWidgets(overrides)


def execute_notebook(*, volume_columns=("database", "volumeName"),
                     volume_rows=(("lakehouse_ai", "landing"),), widget_values=None):
    source = NOTEBOOK_PATH.read_text(encoding="utf-8")
    namespace = {
        "spark": FakeSpark(volume_columns, volume_rows),
        "dbutils": FakeDbutils(widget_values),
    }
    output = StringIO()
    with redirect_stdout(output):
        exec(compile(source, str(NOTEBOOK_PATH), "exec"), namespace)
    return namespace, output.getvalue()


def test_notebook_finds_actual_two_column_show_volumes_result():
    namespace, _ = execute_notebook()

    assert namespace["volume_names"] == {"landing"}


def test_notebook_volume_column_lookup_is_case_insensitive():
    namespace, _ = execute_notebook(
        volume_columns=("DATABASE", "VOLUMENAME"),
    )

    assert namespace["volume_names"] == {"landing"}


@pytest.mark.parametrize("rows", [(("lakehouse_ai", "another_volume"),), ()])
def test_notebook_reports_missing_volume(rows):
    with pytest.raises(ValueError, match="Configured project volume tricodingdaily.lakehouse_ai.landing does not exist"):
        execute_notebook(volume_rows=rows)


def test_notebook_reports_unexpected_show_volumes_schema():
    with pytest.raises(ValueError, match="Unexpected SHOW VOLUMES result schema"):
        execute_notebook(volume_columns=("first", "second"))


def test_notebook_preserves_supported_legacy_volume_result_shape():
    namespace, _ = execute_notebook(
        volume_columns=("catalog_name", "schema_name", "name", "comment"),
        volume_rows=(("tricodingdaily", "lakehouse_ai", "landing", ""),),
    )

    assert namespace["volume_names"] == {"landing"}


def test_notebook_executes_inspection_only_without_mutating_sql():
    namespace, output = execute_notebook(
        widget_values={"execute_writes": "false", "write_confirmation": ""},
    )

    assert namespace["authorized"] is False
    assert (namespace["catalog"], namespace["schema"], namespace["volume"]) == (
        "tricodingdaily", "lakehouse_ai", "landing")
    assert namespace["volume_root"] == "/Volumes/tricodingdaily/lakehouse_ai/landing"
    assert namespace["write_requested"] is False
    assert "Execution mode: INSPECTION ONLY" in output
    assert "No cloud mutations (inspection-only mode)" in output
    assert all(statement.startswith("SHOW ") for statement in namespace["spark"].statements)
    assert namespace["dbutils"].widgets.values["write_confirmation"] == ""
    assert namespace["spark"].config["spark.sql.session.timeZone"] == "UTC"


def test_notebook_write_authorization_requires_both_explicit_values():
    tree = ast.parse(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    helper = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "writes_are_authorized")
    namespace = {"catalog": "tricodingdaily", "schema": "lakehouse_ai"}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(NOTEBOOK_PATH), "exec"), namespace)

    authorize = namespace["writes_are_authorized"]
    assert not authorize(False, "")
    assert not authorize(False, "WRITE tricodingdaily.lakehouse_ai")
    assert not authorize(True, "")
    assert authorize(True, "WRITE tricodingdaily.lakehouse_ai")


def test_notebook_retains_embedding_alias_and_bigint_count():
    source = NOTEBOOK_PATH.read_text(encoding="utf-8")

    assert 'F.col("embedding").cast("array<float>").alias("embedding")' in source
    assert 'F.count("*").cast("bigint").alias("chunk_count")' in source
    assert "validate_source_schema(table, source_columns, key)" in source
    assert "validate_source_merge_key_uniqueness(table, key, duplicate_count)" in source


@pytest.mark.parametrize("actual", ["void", "null"])
def test_notebook_accepts_all_null_optional_category(actual):
    from lakehouse_databricks.validation import input_type_ok

    assert input_type_ok("category", "string", actual)
    assert not input_type_ok("source_name", "string", actual)
    # The notebook must use the shared validator, not a local copy.
    assert "validate_input_schema(actual_types)" in NOTEBOOK_PATH.read_text(encoding="utf-8")


def test_notebook_requires_complete_manifest_and_validates_targets_before_gold():
    source = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "Versioned JSONL requires document_chunk_count completeness metadata" in source
    assert "observed_chunks" in source and "expected_chunks" in source
    assert "target detail tables have broken version/chunk references" in source
    assert source.index("detail_tables =") < source.index('merge_source("ai_docs_gold"')
    assert source.index("orphan_embeddings") < source.index('merge_source("ai_docs_gold"')
