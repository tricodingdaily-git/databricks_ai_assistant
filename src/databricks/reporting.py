"""Spark-backed input metrics and status helpers for inspection reports."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pyspark.sql import DataFrame, functions as F


REQUIRED_INPUT_FIELDS = (
    "doc_id", "chunk_id", "source_name", "source_path", "content_sha256", "category",
    "page_count", "extracted_text", "chunk_index", "page_number", "chunk_text",
    "model_version", "dimension", "embedding",
)
DOCUMENT_METADATA_FIELDS = (
    "source_name", "source_path", "content_sha256", "category", "page_count", "extracted_text",
)
FAILURE_METRICS = (
    "required_field_failures", "invalid_embedding_count", "dimension_failure_count",
    "normalization_failure_count", "duplicate_chunk_id_count",
    "document_metadata_inconsistency_count",
)


def aggregate_input_metrics(
    rows: DataFrame,
    *,
    embedding_dimension: int = 384,
    normalization_tolerance: float = 0.01,
) -> dict[str, int]:
    """Calculate inspection metrics with Spark aggregations and return scalar counts."""
    available = {field.name.casefold() for field in rows.schema.fields}
    missing = sorted(set(REQUIRED_INPUT_FIELDS) - available)
    if missing:
        raise ValueError(f"Cannot aggregate input metrics; required fields are missing: {missing}")

    required_failure = None
    for name in REQUIRED_INPUT_FIELDS:
        condition = F.col(name).isNull()
        if name in {"doc_id", "chunk_id", "chunk_text"}:
            condition = condition | (F.length(F.trim(F.col(name))) == 0)
        required_failure = condition if required_failure is None else required_failure | condition

    invalid_embedding = F.coalesce(
        F.col("embedding").isNull()
        | F.expr(
            "exists(embedding, x -> x is null or isnan(cast(x as double)) or "
            "abs(cast(x as double)) = cast('Infinity' as double))"
        ),
        F.lit(True),
    )
    dimension_failure = F.coalesce(
        (F.col("dimension") != embedding_dimension)
        | (F.size("embedding") != embedding_dimension),
        F.lit(True),
    )
    norm = F.expr(
        "sqrt(aggregate(embedding, cast(0.0 as double), "
        "(acc, x) -> acc + cast(x as double) * cast(x as double)))"
    )
    normalization_failure = F.when(
        invalid_embedding | dimension_failure,
        F.lit(False),
    ).otherwise(F.coalesce(F.abs(norm - 1.0) > normalization_tolerance, F.lit(True)))

    aggregate = rows.agg(
        F.count(F.lit(1)).alias("total_records"),
        F.countDistinct("doc_id").alias("unique_documents"),
        F.countDistinct("chunk_id").alias("unique_chunks"),
        F.coalesce(F.sum(F.when(required_failure, 1).otherwise(0)), F.lit(0))
        .alias("required_field_failures"),
        F.coalesce(F.sum(F.when(invalid_embedding, 1).otherwise(0)), F.lit(0))
        .alias("invalid_embedding_count"),
        F.coalesce(F.sum(F.when(dimension_failure, 1).otherwise(0)), F.lit(0))
        .alias("dimension_failure_count"),
        F.coalesce(F.sum(F.when(normalization_failure, 1).otherwise(0)), F.lit(0))
        .alias("normalization_failure_count"),
    ).first().asDict()

    duplicate_chunk_id_count = (
        rows.filter(F.col("chunk_id").isNotNull())
        .groupBy("chunk_id")
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    consistency = rows.groupBy("doc_id").agg(*[
        F.countDistinct(
            F.struct(
                F.col(name).isNull().alias("is_null"),
                F.col(name).alias("value"),
            )
        ).alias(f"metadata_values_{index}")
        for index, name in enumerate(DOCUMENT_METADATA_FIELDS)
    ])
    inconsistency_condition = None
    for index, _ in enumerate(DOCUMENT_METADATA_FIELDS):
        condition = F.col(f"metadata_values_{index}") > 1
        inconsistency_condition = (
            condition if inconsistency_condition is None
            else inconsistency_condition | condition
        )
    document_metadata_inconsistency_count = consistency.filter(inconsistency_condition).count()

    return {
        **{name: int(value or 0) for name, value in aggregate.items()},
        "duplicate_chunk_id_count": int(duplicate_chunk_id_count),
        "document_metadata_inconsistency_count": int(document_metadata_inconsistency_count),
    }


def failure_status(failure_count: int | None) -> str:
    """Return UNKNOWN until a failure metric was evaluated."""
    if failure_count is None:
        return "UNKNOWN"
    return "PASS" if failure_count == 0 else "FAIL"


def input_count_status(record_count: int | None) -> str:
    """An empty input fails the non-empty input check; a missing count is unknown."""
    if record_count is None:
        return "UNKNOWN"
    return "PASS" if record_count > 0 else "FAIL"


def validation_status(
    metrics: Mapping[str, Any] | None,
    *,
    schema_valid: bool | None = True,
) -> str:
    """Summarize checks without treating unavailable metrics as successful."""
    if schema_valid is False:
        return "FAIL"
    if schema_valid is None or metrics is None:
        return "UNKNOWN"
    count_status = input_count_status(metrics.get("total_records"))
    if count_status != "PASS":
        return count_status
    statuses = [failure_status(metrics.get(name)) for name in FAILURE_METRICS]
    if "FAIL" in statuses:
        return "FAIL"
    if "UNKNOWN" in statuses:
        return "UNKNOWN"
    return "PASS"


def table_status(exists: bool | None) -> str:
    """Report a missing target distinctly from an unperformed metadata check."""
    if exists is None:
        return "UNKNOWN"
    return "PASS" if exists else "MISSING"


def source_count_status(source_count: int | None) -> str:
    """Report whether a generated source count was actually measured."""
    return "UNKNOWN" if source_count is None else "PASS"


def format_input_metrics(metrics: Mapping[str, Any] | None) -> list[str]:
    """Format input metrics with explicit statuses; absent measurements stay UNKNOWN."""
    if metrics is None:
        return [
            "Total JSONL records: UNKNOWN [UNKNOWN]",
            "Unique document count: UNKNOWN [UNKNOWN]",
            "Unique chunk count: UNKNOWN [UNKNOWN]",
            "Duplicate chunk ID count: UNKNOWN [UNKNOWN]",
            "Null/empty required-field failures: UNKNOWN [UNKNOWN]",
            "Invalid embedding count: UNKNOWN [UNKNOWN]",
            "Embedding dimension failures: UNKNOWN [UNKNOWN]",
            "Embedding normalization failures: UNKNOWN [UNKNOWN]",
            "Repeated document metadata inconsistencies: UNKNOWN [UNKNOWN]",
            "Input validation status: UNKNOWN",
        ]

    count_labels = (
        ("total_records", "Total JSONL records", input_count_status),
        ("unique_documents", "Unique document count", source_count_status),
        ("unique_chunks", "Unique chunk count", source_count_status),
    )
    lines = []
    for key, label, status_function in count_labels:
        value = metrics.get(key)
        status = status_function(value)
        lines.append(f"{label}: {value if value is not None else 'UNKNOWN'} [{status}]")

    failure_labels = (
        ("duplicate_chunk_id_count", "Duplicate chunk ID count"),
        ("required_field_failures", "Null/empty required-field failures"),
        ("invalid_embedding_count", "Invalid embedding count"),
        ("dimension_failure_count", "Embedding dimension failures"),
        ("normalization_failure_count", "Embedding normalization failures"),
        ("document_metadata_inconsistency_count", "Repeated document metadata inconsistencies"),
    )
    for key, label in failure_labels:
        value = metrics.get(key)
        status = failure_status(value)
        lines.append(f"{label}: {value if value is not None else 'UNKNOWN'} [{status}]")
    lines.append(f"Input validation status: {validation_status(metrics)}")
    return lines
