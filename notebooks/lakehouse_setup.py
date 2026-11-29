# Databricks notebook source
# Run only after configuring a Databricks Git folder and selecting Unity Catalog compute.
# This notebook inspects existing objects first. The input is uploaded through the verified
# Unity Catalog Files API; local Python must not treat a /Volumes path as a local drive.

import os
import sys

for candidate in (os.path.abspath("src"), os.path.abspath(os.path.join("..", "src"))):
    if os.path.isdir(candidate) and candidate not in sys.path:
        sys.path.insert(0, candidate)

dbutils.widgets.text("input_path", "", "Uploaded ingest JSONL volume path (optional)")

catalog = "workspace"
schema = "default"
tables = ["ai_docs_bronze", "ai_docs_silver", "ai_docs_chunks", "ai_docs_embeddings", "ai_docs_gold"]

print(f"Target: {catalog}.{schema}")
display(spark.sql(f"SHOW TABLES IN `{catalog}`.`{schema}`"))
display(spark.sql(f"SHOW VOLUMES IN `{catalog}`.`{schema}`"))

existing = {row.tableName for row in spark.sql(f"SHOW TABLES IN `{catalog}`.`{schema}`").collect()}
for table in tables:
    if table in existing:
        print(f"Existing table (left untouched): {catalog}.{schema}.{table}")
        display(spark.sql(f"DESCRIBE TABLE `{catalog}`.`{schema}`.`{table}`"))
    else:
        print(f"Missing table (not created by this inspection notebook): {catalog}.{schema}.{table}")

input_path = dbutils.widgets.get("input_path").strip()
if not input_path:
    print("Inspection only. Set input_path to an uploaded JSONL file to create missing tables and merge.")
else:
    prefix = f"/Volumes/{catalog}/{schema}/"
    if not input_path.startswith(prefix) or ".." in input_path.split("/"):
        raise ValueError(f"input_path must be inside the verified {prefix} volume namespace")

    from delta.tables import DeltaTable
    from pyspark.sql import functions as F

    rows = spark.read.json(input_path)
    if rows.limit(1).count() == 0:
        raise ValueError("Input JSONL contains no rows")
    bad_vectors = rows.filter((F.col("dimension") != 384) | (F.size("embedding") != 384)).limit(1).count()
    if bad_vectors:
        raise ValueError("Embedding dimension validation failed; expected 384 values per chunk")
    bad_content = rows.filter(F.col("chunk_text").isNull() | (F.length(F.trim("chunk_text")) == 0)).limit(1).count()
    if bad_content:
        raise ValueError("Data quality validation failed: a chunk has no text")
    norm = F.expr("sqrt(aggregate(embedding, cast(0 as double), (acc, x) -> acc + x * x))")
    bad_norm = rows.withColumn("vector_norm", norm).filter(F.abs(F.col("vector_norm") - 1.0) > 0.01).limit(1).count()
    if bad_norm:
        raise ValueError("Data quality validation failed: an embedding is not normalized")

    definitions = {
        "ai_docs_bronze": "doc_id STRING, source_name STRING, source_path STRING, content_sha256 STRING, category STRING, ingested_at TIMESTAMP",
        "ai_docs_silver": "doc_id STRING, source_name STRING, content_sha256 STRING, category STRING, page_count INT, extracted_text STRING, processed_at TIMESTAMP",
        "ai_docs_chunks": "chunk_id STRING, doc_id STRING, chunk_index INT, page_number INT, chunk_text STRING, category STRING, source_name STRING",
        "ai_docs_embeddings": "chunk_id STRING, model_version STRING, dimension INT, embedding ARRAY<FLOAT>",
        "ai_docs_gold": "doc_id STRING, source_name STRING, category STRING, chunk_count INT, quality_pass BOOLEAN, refreshed_at TIMESTAMP",
    }
    expected = {
        "ai_docs_bronze": {"doc_id", "source_name", "source_path", "content_sha256", "category", "ingested_at"},
        "ai_docs_silver": {"doc_id", "source_name", "content_sha256", "category", "page_count", "extracted_text", "processed_at"},
        "ai_docs_chunks": {"chunk_id", "doc_id", "chunk_index", "page_number", "chunk_text", "category", "source_name"},
        "ai_docs_embeddings": {"chunk_id", "model_version", "dimension", "embedding"},
        "ai_docs_gold": {"doc_id", "source_name", "category", "chunk_count", "quality_pass", "refreshed_at"},
    }
    # Validate every existing table before any DDL or data mutation.
    schema_errors = []
    for table in tables:
        if table in existing:
            actual = {field.name.casefold() for field in spark.table(f"`{catalog}`.`{schema}`.`{table}`").schema.fields}
            missing = expected[table] - actual
            if missing:
                schema_errors.append(f"{table}: missing {sorted(missing)}")
    if schema_errors:
        raise ValueError("Existing table schema mismatch; no writes made: " + "; ".join(schema_errors))

    for table, definition in definitions.items():
        if table not in existing:
            spark.sql(f"CREATE TABLE `{catalog}`.`{schema}`.`{table}` ({definition}) USING DELTA")

    bronze = rows.select("doc_id", "source_name", "source_path", "content_sha256", "category").dropDuplicates(["doc_id"]).withColumn("ingested_at", F.current_timestamp())
    silver = rows.select("doc_id", "source_name", "content_sha256", "category", "page_count", "extracted_text").dropDuplicates(["doc_id"]).withColumn("processed_at", F.current_timestamp())
    chunks = rows.select("chunk_id", "doc_id", "chunk_index", "page_number", F.col("chunk_text"), "category", "source_name").dropDuplicates(["chunk_id"])
    embeddings = rows.select("chunk_id", "model_version", "dimension", F.col("embedding").cast("array<float>")).dropDuplicates(["chunk_id"])
    gold = chunks.groupBy("doc_id").agg(F.first("source_name").alias("source_name"), F.first("category").alias("category"), F.count("*").alias("chunk_count")).withColumn("quality_pass", F.col("chunk_count") > 0).withColumn("refreshed_at", F.current_timestamp())

    sources = {"ai_docs_bronze": bronze, "ai_docs_silver": silver, "ai_docs_chunks": chunks,
               "ai_docs_embeddings": embeddings, "ai_docs_gold": gold}
    keys = {"ai_docs_bronze": "doc_id", "ai_docs_silver": "doc_id", "ai_docs_chunks": "chunk_id",
            "ai_docs_embeddings": "chunk_id", "ai_docs_gold": "doc_id"}
    for table, source in sources.items():
        target = f"`{catalog}`.`{schema}`.`{table}`"
        condition = f"t.{keys[table]} = s.{keys[table]}"
        DeltaTable.forName(spark, f"{catalog}.{schema}.{table}").alias("t").merge(source.alias("s"), condition).whenMatchedUpdateAll().whenNotMatchedInsertAll().execute()
        print(f"Merged {source.count()} rows into {target}")
