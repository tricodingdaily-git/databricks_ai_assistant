# Databricks notebook source
# Inspection-only by default. This notebook never creates a schema or volume.
import os
import sys

for candidate in (os.path.abspath("src"), os.path.abspath(os.path.join("..", "src"))):
    if os.path.isdir(candidate) and candidate not in sys.path:
        sys.path.insert(0, candidate)

from databricks.validation import MERGE_KEYS, TABLE_COLUMNS, require_write_authorization, validate_existing_table_schema
from pyspark.sql import functions as F

catalog, schema, volume = "workspace", "ai_agent", "ai_documents"
volume_root = f"/Volumes/{catalog}/{schema}/{volume}"
tables = tuple(TABLE_COLUMNS)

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
volume_names = {str(row[2]) for row in spark.sql(f"SHOW VOLUMES IN `{catalog}`.`{schema}`").collect()}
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

input_path = dbutils.widgets.get("input_path").strip()
write_enabled = dbutils.widgets.get("execute_writes").strip().casefold() == "true"
confirmation = dbutils.widgets.get("write_confirmation").strip()
authorized = write_enabled and confirmation == f"WRITE {catalog}.{schema}"
rows = None
sources = None
if input_path:
    input_path = input_path.replace("\\", "/")
    if not input_path.startswith(volume_root + "/") or ".." in input_path.split("/"):
        raise ValueError(f"input_path must be inside the configured project volume {volume_root}/")
    rows = spark.read.option("mode", "FAILFAST").json(input_path)
    if rows.limit(1).count() == 0:
        raise ValueError("Input JSONL contains no records")

    required_types = {
        "doc_id": "string", "source_name": "string", "source_path": "string",
        "content_sha256": "string", "category": "string", "page_count": "int",
        "extracted_text": "string", "chunk_id": "string", "chunk_index": "int",
        "page_number": "int", "chunk_text": "string", "model_version": "string",
        "dimension": "int", "embedding": "array",
    }
    actual_types = {field.name.casefold(): field.dataType.simpleString().casefold() for field in rows.schema.fields}
    missing = sorted(set(required_types) - actual_types.keys())
    if missing:
        raise ValueError(f"JSONL input is missing required fields: {missing}")
    def type_ok(expected, actual):
        if expected == "int":
            return actual in {"int", "bigint"}
        if expected == "array":
            return actual in {"array<float>", "array<double>"}
        return expected == actual
    incompatible = [f"{name}: expected {kind}, found {actual_types[name]}"
                    for name, kind in required_types.items() if not type_ok(kind, actual_types[name])]
    if incompatible:
        raise ValueError("JSONL input has incompatible field types: " + "; ".join(incompatible))

    required = ("doc_id", "chunk_id", "source_name", "source_path", "content_sha256", "category",
                "page_count", "extracted_text", "chunk_index", "page_number", "chunk_text", "model_version",
                "dimension", "embedding")
    nulls = None
    for name in required:
        term = F.col(name).isNull()
        nulls = term if nulls is None else nulls | term
    if rows.filter(nulls).limit(1).count():
        raise ValueError("JSONL input contains null in a required field")
    if rows.filter((F.length(F.trim("doc_id")) == 0) | (F.length(F.trim("chunk_id")) == 0) |
                   (F.length(F.trim("chunk_text")) == 0)).limit(1).count():
        raise ValueError("JSONL doc_id, chunk_id, and chunk_text must be non-empty")
    if rows.filter((F.col("dimension") != 384) | (F.size("embedding") != 384)).limit(1).count():
        raise ValueError("Embedding dimension validation failed; expected 384 values")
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
    doc_fields = ["source_name", "source_path", "content_sha256", "category", "page_count", "extracted_text"]
    doc_counts = rows.groupBy("doc_id").agg(*[F.countDistinct(name).alias(f"n_{i}")
                                               for i, name in enumerate(doc_fields)])
    if doc_counts.filter(" or ".join(f"n_{i} > 1" for i in range(len(doc_fields)))).limit(1).count():
        raise ValueError("JSONL contains inconsistent values for a repeated doc_id")

    bronze = rows.select("doc_id", "source_name", "source_path", "content_sha256", "category").dropDuplicates(["doc_id"]).withColumn("ingested_at", F.current_timestamp())
    silver = rows.select("doc_id", "source_name", "content_sha256", "category", "page_count", "extracted_text").dropDuplicates(["doc_id"]).withColumn("processed_at", F.current_timestamp())
    chunks = rows.select("chunk_id", "doc_id", "chunk_index", "page_number", "chunk_text", "category", "source_name")
    # Exported JSON decimal vectors infer as ARRAY<DOUBLE>; explicitly cast validated floats
    # to the target ARRAY<FLOAT> representation before building merge sources.
    embeddings = rows.select("chunk_id", "model_version", "dimension", F.col("embedding").cast("array<float>"))
    gold = chunks.groupBy("doc_id").agg(F.first("source_name").alias("source_name"), F.first("category").alias("category"), F.count("*").alias("chunk_count")).withColumn("quality_pass", F.col("chunk_count") > 0).withColumn("refreshed_at", F.current_timestamp())
    sources = {"ai_docs_bronze": bronze, "ai_docs_silver": silver, "ai_docs_chunks": chunks,
               "ai_docs_embeddings": embeddings, "ai_docs_gold": gold}
    for table, source in sources.items():
        key = MERGE_KEYS[table]
        if source.groupBy(key).count().filter(F.col("count") > 1).limit(1).count():
            raise ValueError(f"Source for {table} contains duplicate MERGE key {key}")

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
if not input_path:
    print("No JSONL input supplied; no CREATE or MERGE actions are possible")
elif not authorized:
    print("Input validated. No cloud mutations; enable execute_writes and confirm the exact target to write.")
else:
    require_write_authorization(write_enabled, confirmation, catalog, schema)
    from delta.tables import DeltaTable
    for table in tables:
        if table not in existing:
            definition = ", ".join(f"`{name}` {kind.upper()}" for name, kind in TABLE_COLUMNS[table].items())
            spark.sql(f"CREATE TABLE `{catalog}`.`{schema}`.`{table}` ({definition}) USING DELTA")
    for table, source in sources.items():
        key = MERGE_KEYS[table]
        qualified = f"`{catalog}`.`{schema}`.`{table}`"
        condition = f"t.`{key}` = s.`{key}`"
        DeltaTable.forName(spark, f"{catalog}.{schema}.{table}").alias("t").merge(
            source.alias("s"), condition).whenMatchedUpdateAll().whenNotMatchedInsertAll().execute()
        print(f"Merged {source.count()} rows into {qualified}")
