# Databricks notebook source
# Inspection-only by default. This notebook never creates a schema or volume.
# No %pip install is needed or wanted: the Databricks runtime provides
# PySpark/Delta, and this notebook only needs the project's pure-Python
# validation/reporting modules. Installing the full project would pull
# torch/faiss/streamlit onto serverless for no reason.
import os
import sys


def _find_project_src():
    """Locate src/lakehouse_databricks without assuming the working directory.

    The project package is named lakehouse_databricks (not databricks) so it
    can never collide with the Databricks SDK/runtime package. Search, in
    order: $LAKEHOUSE_REPO_ROOT, this file's ancestors (Git folders), then
    the current directory and its ancestors.
    """
    candidates = []
    env_root = os.environ.get("LAKEHOUSE_REPO_ROOT")
    if env_root:
        candidates.append(env_root)
    notebook_file = globals().get("__file__")
    if notebook_file:
        candidates.extend(str(parent) for parent in
                          __import__("pathlib").Path(notebook_file).resolve().parents)
    cwd = os.getcwd()
    candidates.append(cwd)
    candidates.extend(str(parent) for parent in __import__("pathlib").Path(cwd).resolve().parents)
    for candidate in candidates:
        src = os.path.join(candidate, "src")
        if os.path.isfile(os.path.join(src, "lakehouse_databricks", "validation.py")):
            return src
        if os.path.isfile(os.path.join(candidate, "lakehouse_databricks", "validation.py")):
            return candidate
    raise RuntimeError(
        "Could not locate src/lakehouse_databricks. Run from the cloned Git "
        "folder or set LAKEHOUSE_REPO_ROOT to the repository root.")


_src = _find_project_src()
if _src not in sys.path:
    sys.path.insert(0, _src)

from pyspark.sql import functions as F

from lakehouse_databricks.reporting import (
    aggregate_input_metrics,
    format_input_metrics,
    input_count_status,
    source_count_status,
    table_status,
    validation_status,
)
from lakehouse_databricks.validation import (
    MERGE_KEYS,
    PREFLIGHT_RELATIONSHIPS,
    TABLE_COLUMNS,
    require_write_authorization,
    validate_existing_table_schema,
    validate_input_schema,
    validate_source_merge_key_uniqueness,
    validate_source_schema,
)


def _resolve_spark():
    session = globals().get("spark")
    if session is not None:
        return session
    from pyspark.sql import SparkSession

    session = SparkSession.getActiveSession()
    if session is None:
        raise RuntimeError(
            "No active Spark session. Run this as a Databricks notebook/job "
            "with Spark attached; it does not create its own cluster session.")
    return session


def _resolve_dbutils(session):
    utils = globals().get("dbutils")
    if utils is not None:
        return utils
    try:
        from pyspark.dbutils import DBUtils

        return DBUtils(session)
    except Exception as exc:
        raise RuntimeError(
            "dbutils is unavailable. Run inside Databricks (notebook or job) "
            "so widgets can be read.") from exc


spark = _resolve_spark()
dbutils = _resolve_dbutils(spark)

spark.conf.set("spark.sql.session.timeZone", "UTC")

dbutils.widgets.text("catalog", "tricodingdaily", "Target catalog")
dbutils.widgets.text("schema", "lakehouse_ai", "Target schema")
dbutils.widgets.text("volume", "landing", "Target volume")
catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()
volume = dbutils.widgets.get("volume").strip()
for _name, _value in (("catalog", catalog), ("schema", schema), ("volume", volume)):
    if not _value.replace("_", "").isalnum() or not _value[0].isalpha():
        raise ValueError(f"Widget {_name} must be a simple identifier, got {_value!r}")
volume_root = f"/Volumes/{catalog}/{schema}/{volume}"
tables = tuple(TABLE_COLUMNS)


def volume_names_from_result(result):
    """Read volume names from SHOW VOLUMES while supporting known result schemas."""
    columns = [str(name) for name in result.columns]
    normalized = [name.casefold().replace("_", "") for name in columns]
    volume_column = next((index for index, name in enumerate(normalized)
                          if name in {"name", "volumename", "volume"}), None)
    if volume_column is None:
        scope_columns = {"catalog", "catalogname", "database", "databasename", "schema", "schemaname"}
        if (len(normalized) > 2
                and normalized[0] in scope_columns
                and normalized[1] in scope_columns):
            volume_column = 2
        else:
            raise ValueError(
                "Unexpected SHOW VOLUMES result schema: expected a name/volumeName column "
                f"or a supported three-column scope shape; found {columns!r}"
            )

    rows = result.collect()
    if any(len(row) <= volume_column for row in rows):
        raise ValueError(f"Unexpected SHOW VOLUMES row shape for columns {columns!r}")
    return {str(row[volume_column]) for row in rows}


def writes_are_authorized(write_enabled, confirmation):
    return bool(write_enabled) and confirmation == f"WRITE {catalog}.{schema}"


def target_preflight_errors(session, catalog_name, schema_name, existing_tables):
    """Read-only integrity gate over existing target tables.

    Returns a list of blocking problems: non-Delta format, null/empty or
    duplicate merge keys, and orphan child rows. Missing tables are not
    errors (the guarded write path may create them), but a populated child
    whose parent table is missing is already orphaned. This must run and
    pass before any CREATE or MERGE so dirty targets are never partially
    written.
    """
    errors = []
    frames = {}
    for table in tables:
        if table not in existing_tables:
            continue
        qualified = f"{catalog_name}.{schema_name}.{table}"
        try:
            detail_rows = session.sql(
                f"DESCRIBE DETAIL `{catalog_name}`.`{schema_name}`.`{table}`").collect()
            formats = {str(value).casefold() for row in detail_rows for value in row
                       if isinstance(value, str)}
            if "delta" not in formats:
                errors.append(f"{qualified} is not a Delta table (DESCRIBE DETAIL format missing)")
        except Exception as exc:  # noqa: BLE001 - surface any backend failure in UI/report
            errors.append(f"{qualified} Delta format could not be verified: {type(exc).__name__}")
        frame = session.table(qualified)
        frames[table] = frame
        key = MERGE_KEYS[table]
        bad_keys = frame.filter(
            F.col(key).isNull() | (F.trim(F.col(key).cast("string")) == "")
        ).limit(1).count()
        if bad_keys:
            errors.append(f"{qualified} contains null or empty merge key {key}")
        duplicates = (frame.filter(F.col(key).isNotNull())
                      .groupBy(key).count().filter(F.col("count") > 1).limit(1).count())
        if duplicates:
            errors.append(f"{qualified} contains duplicate merge key {key} values")
    for child, child_cols, parent, parent_cols in PREFLIGHT_RELATIONSHIPS:
        if child not in frames:
            continue
        child_keys = [c.strip() for c in child_cols.split(",")]
        parent_keys = [c.strip() for c in parent_cols.split(",")]
        if parent not in frames:
            if frames[child].limit(1).count():
                errors.append(
                    f"{catalog_name}.{schema_name}.{child} has rows but parent "
                    f"{parent} is missing; existing rows are orphaned")
            continue
        orphans = frames[child].join(
            frames[parent].select(*parent_keys).distinct(),
            [frames[child][c] == frames[parent][p] for c, p in zip(child_keys, parent_keys)],
            "left_anti",
        ).limit(1).count()
        if orphans:
            errors.append(
                f"{catalog_name}.{schema_name}.{child} contains orphan rows "
                f"referencing missing {parent} ({parent_cols})")
    return errors


dbutils.widgets.text("input_path", "", "JSONL path inside the project volume (optional)")
dbutils.widgets.dropdown("execute_writes", "false", ["false", "true"], "Enable CREATE/MERGE writes")
dbutils.widgets.text("write_confirmation", "", f"Type WRITE {catalog}.{schema} to confirm writes")

print(f"Target catalog: {catalog}")
catalog_names = {str(row[0]) for row in spark.sql("SHOW CATALOGS").collect()}
if catalog not in catalog_names:
    raise ValueError(f"Configured project catalog {catalog!r} does not exist; no fallback is used")

print(f"Target schema: {catalog}.{schema}")
schema_names = {str(row[0]) for row in spark.sql(f"SHOW SCHEMAS IN `{catalog}`").collect()}
if schema not in schema_names:
    raise ValueError(f"Configured project schema {catalog}.{schema} does not exist; inspection will not create it")

print(f"Target volume: {catalog}.{schema}.{volume}")
volume_result = spark.sql(f"SHOW VOLUMES IN `{catalog}`.`{schema}`")
volume_names = volume_names_from_result(volume_result)
if volume not in volume_names:
    raise ValueError(f"Configured project volume {catalog}.{schema}.{volume} does not exist; inspection will not create it")
print(f"Configured volume path: {volume_root}/")

existing = {row.tableName for row in spark.sql(f"SHOW TABLES IN `{catalog}`.`{schema}`").collect()}
for table in tables:
    qualified = f"{catalog}.{schema}.{table}"
    if table in existing:
        print(f"Existing table (read-only validation): {qualified}")
        description = spark.sql(f"DESCRIBE TABLE `{catalog}`.`{schema}`.`{table}`").collect()
        validate_existing_table_schema(table, [(str(row[0]), str(row[1])) for row in description])
    else:
        print(f"Missing table (inspection will not create): {qualified}")

preflight_errors = target_preflight_errors(spark, catalog, schema, existing)
if preflight_errors:
    print("Target preflight: BLOCKED")
    for error in preflight_errors:
        print(f" - {error}")
else:
    print("Target preflight: PASS (missing tables are create-ok; existing tables are clean)")

input_path = dbutils.widgets.get("input_path").strip()
write_enabled = dbutils.widgets.get("execute_writes").strip().casefold() == "true"
confirmation = dbutils.widgets.get("write_confirmation").strip()
authorized = writes_are_authorized(write_enabled, confirmation)
rows = None
sources = None
input_metrics = None
source_counts = {}
if input_path:
    input_path = input_path.replace("\\", "/")
    if not input_path.startswith(volume_root + "/") or ".." in input_path.split("/"):
        raise ValueError(f"input_path must be inside the configured project volume {volume_root}/")
    if any(char in input_path for char in "*?[]{}") or not input_path.casefold().endswith(".jsonl"):
        raise ValueError("input_path must be a single .jsonl file, not a glob pattern or directory")
    rows = spark.read.option("mode", "FAILFAST").json(input_path)

    actual_types = {field.name.casefold(): field.dataType.simpleString().casefold() for field in rows.schema.fields}
    missing, incompatible = validate_input_schema(actual_types)
    if missing:
        print("Input file accessibility: PASS")
        record_count = int(rows.count())
        print(f"Total input records: {record_count} [{input_count_status(record_count)}]")
        for metric_line in format_input_metrics(None)[1:-1]:
            print(metric_line)
        print(f"Input schema status: FAIL; missing fields: {missing}")
        print("Validation status: FAIL")
        raise ValueError(f"JSONL input is missing required fields: {missing}")
    if incompatible:
        print("Input file accessibility: PASS")
        record_count = int(rows.count())
        print(f"Total input records: {record_count} [{input_count_status(record_count)}]")
        for metric_line in format_input_metrics(None)[1:-1]:
            print(metric_line)
        print("Input schema status: FAIL")
        print(f"Incompatible fields: {incompatible}")
        print("Validation status: FAIL")
        raise ValueError("JSONL input has incompatible field types: " + "; ".join(incompatible))

    # Spark can infer an all-null optional field as NullType (simpleString: "void").
    # Cast it to the contract's string type before building the source DataFrames.
    rows = rows.withColumn("category", F.col("category").cast("string"))

    # Backward-compatible identifiers for the already validated pre-version JSONL format.
    version_id_supplied = "version_id" in actual_types
    manifest_supplied = "document_chunk_count" in actual_types
    if version_id_supplied and not manifest_supplied:
        raise ValueError("Versioned JSONL requires document_chunk_count completeness metadata")
    if (write_enabled or confirmation) and (not version_id_supplied or not manifest_supplied):
        raise ValueError("Writes require hybrid version IDs and document_chunk_count completeness metadata")
    if not version_id_supplied:
        rows = rows.withColumn("version_id", F.sha2(F.concat_ws(":", "doc_id", "content_sha256"), 256))
    if "embedding_id" not in actual_types:
        rows = rows.withColumn("embedding_id", F.sha2(F.concat_ws(":", "chunk_id", "model_version"), 256))
    expected_embedding = F.sha2(F.concat_ws(":", "chunk_id", "model_version"), 256)
    if rows.filter(F.col("embedding_id") != expected_embedding).limit(1).count():
        raise ValueError("JSONL embedding_id does not match chunk_id and model_version")
    if version_id_supplied:
        expected_version = F.sha2(F.concat_ws(":", "doc_id", "content_sha256"), 256)
        expected_doc = F.sha2(F.lower(F.col("source_path")), 256)
        expected_chunk = F.sha2(F.concat_ws(":", "doc_id", "version_id", "page_number",
                                             "chunk_index", "chunk_text"), 256)
        expected_embedding = F.sha2(F.concat_ws(":", "chunk_id", "model_version"), 256)
        invalid_path = (F.col("source_path").startswith("/") |
                        F.col("source_path").contains("\\") |
                        F.col("source_path").contains("//") |
                        F.col("source_path").contains("/./") |
                        F.col("source_path").contains("/../") |
                        F.col("source_path").endswith("/") |
                        F.col("source_path").rlike("(^|/)\\.{1,2}(/|$)") |
                        F.col("source_path").rlike("(^|/)[^/]*[. ](/|$)") |
                        F.col("source_path").contains(":") |
                        (F.lower(F.col("source_path")) != F.col("source_path")) |
                        F.col("source_path").rlike('[<>:"|?*]') |
                        F.col("source_path").rlike("(^|/)(con|prn|aux|nul|com[1-9]|lpt[1-9])(\\.[^/]*)?(/|$)"))
        if rows.filter((F.col("version_id") != expected_version) |
                       (F.col("doc_id") != expected_doc) | (F.col("chunk_id") != expected_chunk) |
                       (F.col("embedding_id") != expected_embedding) | invalid_path).limit(1).count():
            raise ValueError("Hybrid identity validation failed for doc/version/chunk/embedding IDs or source_path")
    if manifest_supplied:
        completeness = (rows.groupBy("doc_id", "version_id")
                        .agg(F.count("*").alias("observed_chunks"),
                             F.countDistinct("document_chunk_count").alias("declared_counts"),
                             F.min("document_chunk_count").alias("expected_chunks"),
                             F.countDistinct("chunk_index").alias("unique_indexes"),
                             F.min("chunk_index").alias("min_index"),
                             F.max("chunk_index").alias("max_index")))
        if completeness.filter((F.col("declared_counts") != 1) |
                               (F.col("observed_chunks") != F.col("expected_chunks")) |
                               (F.col("expected_chunks") <= 0) |
                               (F.col("unique_indexes") != F.col("expected_chunks")) |
                               (F.col("min_index") != 0) |
                               (F.col("max_index") != F.col("expected_chunks") - 1)).limit(1).count():
            raise ValueError("JSONL document_chunk_count does not match the actual rows; refusing incomplete version")

    input_metrics = aggregate_input_metrics(rows)
    print(f"Input file path: {input_path}")
    print("Input file accessibility: PASS")
    for metric_line in format_input_metrics(input_metrics):
        print(metric_line)
    print("Embedding dimension required: 384")
    print("Embedding normalization tolerance: 0.01")
    if input_metrics["total_records"] == 0:
        raise ValueError("Input JSONL contains no records")

    required = ("doc_id", "chunk_id", "source_name", "source_path", "content_sha256",
                "page_count", "extracted_text", "chunk_index", "page_number", "chunk_text", "model_version",
                "dimension", "embedding")
    if manifest_supplied:
        required += ("version_id", "embedding_id", "document_chunk_count")
    elif "embedding_id" in actual_types:
        required += ("embedding_id",)
    nulls = None
    for name in required:
        term = F.col(name).isNull()
        nulls = term if nulls is None else nulls | term
    if rows.filter(nulls).limit(1).count():
        raise ValueError("JSONL input contains null in a required field")
    if rows.filter((F.length(F.trim("doc_id")) == 0) | (F.length(F.trim("chunk_id")) == 0) |
                   (F.length(F.trim("source_name")) == 0) | (F.length(F.trim("content_sha256")) == 0) |
                   (F.length(F.trim("model_version")) == 0) | (F.length(F.trim("chunk_text")) == 0) |
                   (~F.col("content_sha256").rlike("^[0-9a-f]{64}$"))).limit(1).count():
        raise ValueError("JSONL identity, source, model, hash, and chunk fields must be valid and non-empty")
    if rows.filter((F.col("dimension") != 384) | (F.size("embedding") != 384)).limit(1).count():
        raise ValueError("Embedding dimension validation failed; expected 384 values")
    if rows.filter((F.col("page_count") <= 0) | (F.col("page_number") <= 0) |
                   (F.col("page_number") > F.col("page_count"))).limit(1).count():
        raise ValueError("JSONL page_number must be within the positive page_count range")
    invalid_vector = F.expr("exists(embedding, x -> x is null or isnan(cast(x as double)) or "
                            "abs(cast(x as double)) = cast('Infinity' as double))")
    if rows.filter(invalid_vector).limit(1).count():
        raise ValueError("Embedding values must be finite and non-null")
    norm = F.expr("sqrt(aggregate(embedding, cast(0.0 as double), "
                  "(acc, x) -> acc + cast(x as double) * cast(x as double)))")
    if rows.withColumn("_norm", norm).filter(F.abs(F.col("_norm") - 1.0) > 0.01).limit(1).count():
        raise ValueError("Embedding vectors must be normalized within tolerance 0.01")
    if rows.groupBy("chunk_id").count().filter(F.col("count") > 1).limit(1).count():
        raise ValueError("JSONL contains duplicate chunk_id merge keys")
    if rows.groupBy("doc_id", "version_id", "chunk_index").count().filter(F.col("count") > 1).limit(1).count():
        raise ValueError("JSONL contains duplicate chunk_index values for a document version")
    doc_fields = ["source_name", "source_path", "content_sha256", "category", "page_count", "extracted_text"]
    doc_counts = rows.groupBy("doc_id", "version_id").agg(*[
        F.countDistinct(F.struct(F.col(name).isNull(), F.col(name).cast("string"))).alias(f"n_{i}")
        for i, name in enumerate(doc_fields)])
    if doc_counts.filter(" or ".join(f"n_{i} > 1" for i in range(len(doc_fields)))).limit(1).count():
        raise ValueError("JSONL contains inconsistent values for a repeated doc_id")
    if (rows.groupBy("doc_id").agg(F.countDistinct("version_id").alias("versions"))
            .filter(F.col("versions") > 1).limit(1).count()):
        raise ValueError("JSONL must contain only the current version for each logical doc_id")

    bronze = rows.select("version_id", "doc_id", "source_name", "source_path", "content_sha256", "category").dropDuplicates(["version_id"]).withColumn("ingested_at", F.current_timestamp())
    silver = rows.select("version_id", "doc_id", "source_name", "content_sha256", "category", F.col("page_count").cast("int").alias("page_count"), "extracted_text").dropDuplicates(["version_id"]).withColumn("processed_at", F.current_timestamp())
    chunks = rows.select("chunk_id", "doc_id", "version_id", F.col("chunk_index").cast("int").alias("chunk_index"), F.col("page_number").cast("int").alias("page_number"), "chunk_text", "category", "source_name")
    # Exported JSON decimal vectors infer as ARRAY<DOUBLE>; explicitly cast validated floats
    # to the target ARRAY<FLOAT> representation before building merge sources.
    embeddings = rows.select(
        "embedding_id", "chunk_id", "model_version", F.col("dimension").cast("int").alias("dimension"),
        F.col("embedding").cast("array<float>").alias("embedding"),
    )
    gold = (rows.groupBy("doc_id")
            .agg(F.first("version_id").alias("version_id"),
                 F.first("content_sha256").alias("content_sha256"),
                 F.first("source_name").alias("source_name"),
                 F.first("category").alias("category"),
                 F.count("*").cast("bigint").alias("chunk_count"))
            .withColumn("quality_pass", F.col("chunk_count") > 0)
            .withColumn("refreshed_at", F.current_timestamp()))
    sources = {"ai_docs_bronze": bronze, "ai_docs_silver": silver, "ai_docs_chunks": chunks,
               "ai_docs_embeddings": embeddings, "ai_docs_gold": gold}
    for table, source in sources.items():
        key = MERGE_KEYS[table]
        source_columns = [(field.name, field.dataType.simpleString()) for field in source.schema.fields]
        validate_source_schema(table, source_columns, key)
        duplicate_count = source.groupBy(key).count().filter(F.col("count") > 1).limit(1).count()
        validate_source_merge_key_uniqueness(table, key, duplicate_count)
    source_counts = {table: int(source.count()) for table, source in sources.items()}

write_requested = write_enabled or bool(confirmation)
planned = []
if input_path and write_requested:
    if not authorized:
        require_write_authorization(write_enabled, confirmation, catalog, schema)
    planned.extend(f"CREATE TABLE {catalog}.{schema}.{table} (missing tables only)"
                   for table in tables if table not in existing)
    planned.extend(f"MERGE {catalog}.{schema}.{table} ON {MERGE_KEYS[table]}" for table in tables)
else:
    planned.append("No cloud mutations (inspection-only mode)")
print(f"Execution mode: {'WRITE ENABLED' if authorized and input_path else 'INSPECTION ONLY'}")
print("Planned actions:")
for action in planned:
    print(f" - {action}")
print("Final execution report:")
print(f"Input file path: {input_path or 'UNKNOWN'}")
print(f"Input file accessibility: {'PASS' if rows is not None else 'UNKNOWN'}")
if input_metrics is None:
    for metric_line in format_input_metrics(None):
        print(metric_line)
else:
    print(f"Total input records: {input_metrics['total_records']} "
          f"[{input_count_status(input_metrics['total_records'])}]")
    print(f"Unique document count: {input_metrics['unique_documents']} [PASS]")
    print(f"Unique chunk count: {input_metrics['unique_chunks']} [PASS]")
    print(f"Validation status: {validation_status(input_metrics)}")
for table in tables:
    exists = table in existing
    print(f"Target table {catalog}.{schema}.{table}: {table_status(exists)}")
    print(f"  Target schema: {TABLE_COLUMNS[table]}")
    print(f"  Merge key: {MERGE_KEYS[table]}")
    if exists:
        print("  Existing target row count: UNKNOWN")
    else:
        print("  Existing target row count: MISSING")
    if table in source_counts:
        print(f"  Source record count: {source_counts[table]} "
              f"[{source_count_status(source_counts[table])}]")
    else:
        print("  Source record count: UNKNOWN [UNKNOWN]")
print(f"Write execution status: {'NOT_EXECUTED' if not authorized else 'UNKNOWN'}")
print(f"Cloud mutation status: {'NOT_EXECUTED' if not authorized else 'UNKNOWN'}")
if not input_path:
    print("No JSONL input supplied; no CREATE or MERGE actions are possible")
elif not authorized:
    print("Input validated. No cloud mutations; enable execute_writes and confirm the exact target to write.")
else:
    require_write_authorization(write_enabled, confirmation, catalog, schema)
    if preflight_errors:
        raise ValueError(
            "Target-integrity preflight blocked all writes; no CREATE or MERGE "
            "was performed. Repair the existing target tables first: "
            + "; ".join(preflight_errors))
    from delta.tables import DeltaTable
    for table in tables:
        if table not in existing:
            definition = ", ".join(f"`{name}` {kind.upper()}" for name, kind in TABLE_COLUMNS[table].items())
            spark.sql(f"CREATE TABLE `{catalog}`.`{schema}`.`{table}` ({definition}) USING DELTA")

    def merge_source(table, source):
        key = MERGE_KEYS[table]
        qualified = f"`{catalog}`.`{schema}`.`{table}`"
        condition = f"t.`{key}` = s.`{key}`"
        DeltaTable.forName(spark, f"{catalog}.{schema}.{table}").alias("t").merge(
            source.alias("s"), condition).whenMatchedUpdateAll().whenNotMatchedInsertAll().execute()
        print(f"Merged {source_counts[table]} rows into {qualified}")

    detail_tables = ("ai_docs_bronze", "ai_docs_silver", "ai_docs_chunks", "ai_docs_embeddings")
    for table in detail_tables:
        merge_source(table, sources[table])

    # Gold is the current-version publication pointer. Verify every detail-table row
    # for this batch exists exactly once and its parent/child relationships hold first.
    target_rows = {}
    for table in detail_tables:
        source = sources[table]
        key = MERGE_KEYS[table]
        expected = source.select(key).distinct()
        target = spark.table(f"{catalog}.{schema}.{table}").join(expected, key, "inner")
        observed = target.count()
        if observed != source_counts[table]:
            raise ValueError(
                f"Cannot publish Gold: {table} target row count for this batch "
                f"is {observed}, expected {source_counts[table]}")
        target_rows[table] = target

    orphan_silver = target_rows["ai_docs_silver"].join(
        target_rows["ai_docs_bronze"].select("doc_id", "version_id"),
        ["doc_id", "version_id"], "left_anti")
    orphan_chunks = target_rows["ai_docs_chunks"].join(
        target_rows["ai_docs_silver"].select("doc_id", "version_id"),
        ["doc_id", "version_id"], "left_anti")
    orphan_embeddings = target_rows["ai_docs_embeddings"].join(
        target_rows["ai_docs_chunks"].select("chunk_id"), "chunk_id", "left_anti")
    if orphan_silver.limit(1).count() or orphan_chunks.limit(1).count() or orphan_embeddings.limit(1).count():
        raise ValueError("Cannot publish Gold: target detail tables have broken version/chunk references")

    gold_source = sources["ai_docs_gold"]
    existing_gold = spark.table(f"{catalog}.{schema}.ai_docs_gold").join(
        gold_source.select("doc_id").distinct(), "doc_id", "inner")
    if existing_gold.count() != existing_gold.select("doc_id").distinct().count():
        raise ValueError("Cannot publish Gold: target contains duplicate logical document keys")
    merge_source("ai_docs_gold", gold_source)
    published = spark.table(f"{catalog}.{schema}.ai_docs_gold").join(
        gold_source.select("doc_id", "version_id"), ["doc_id", "version_id"], "inner")
    if published.count() != source_counts["ai_docs_gold"]:
        raise ValueError("Gold publication verification failed; inspect target current-version pointers")
