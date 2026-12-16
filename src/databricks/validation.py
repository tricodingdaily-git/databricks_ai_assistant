"""Pure local validation shared by the Databricks ingestion path and its tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable


class InputValidationError(ValueError):
    """Raised when an exported JSONL record is unsafe to process."""


REQUIRED_INPUT_TYPES = {
    "doc_id": str, "source_name": str, "source_path": str, "content_sha256": str,
    "category": str, "page_count": int, "extracted_text": str, "chunk_id": str,
    "chunk_index": int, "page_number": int, "chunk_text": str, "model_version": str,
    "dimension": int, "embedding": list,
}

TABLE_COLUMNS = {
    "ai_docs_bronze": {
        "doc_id": "string", "source_name": "string", "source_path": "string",
        "content_sha256": "string", "category": "string", "ingested_at": "timestamp",
    },
    "ai_docs_silver": {
        "doc_id": "string", "source_name": "string", "content_sha256": "string",
        "category": "string", "page_count": "int", "extracted_text": "string",
        "processed_at": "timestamp",
    },
    "ai_docs_chunks": {
        "chunk_id": "string", "doc_id": "string", "chunk_index": "int",
        "page_number": "int", "chunk_text": "string", "category": "string",
        "source_name": "string",
    },
    "ai_docs_embeddings": {
        "chunk_id": "string", "model_version": "string", "dimension": "int",
        "embedding": "array<float>",
    },
    "ai_docs_gold": {
        "doc_id": "string", "source_name": "string", "category": "string",
        "chunk_count": "bigint", "quality_pass": "boolean", "refreshed_at": "timestamp",
    },
}

MERGE_KEYS = {
    "ai_docs_bronze": "doc_id", "ai_docs_silver": "doc_id",
    "ai_docs_chunks": "chunk_id", "ai_docs_embeddings": "chunk_id",
    "ai_docs_gold": "doc_id",
}


def validate_record(record: Any, line_number: int) -> dict[str, Any]:
    prefix = f"JSONL line {line_number}"
    if not isinstance(record, dict):
        raise InputValidationError(f"{prefix}: expected a JSON object")
    missing = sorted(set(REQUIRED_INPUT_TYPES) - record.keys())
    if missing:
        raise InputValidationError(f"{prefix}: missing required fields {missing}")
    for name, expected in REQUIRED_INPUT_TYPES.items():
        value = record[name]
        if expected is int:
            valid = isinstance(value, int) and not isinstance(value, bool)
        elif expected is list:
            valid = isinstance(value, list)
        else:
            valid = isinstance(value, expected)
        if not valid:
            raise InputValidationError(f"{prefix}: field {name!r} must be {expected.__name__}")
    for name in ("doc_id", "chunk_id"):
        if not record[name].strip():
            raise InputValidationError(f"{prefix}: {name} must be non-empty")
    if not record["chunk_text"].strip():
        raise InputValidationError(f"{prefix}: chunk_text must be non-empty")
    if record["dimension"] != 384 or len(record["embedding"]) != 384:
        raise InputValidationError(f"{prefix}: embedding dimension must be exactly 384")
    vector = record["embedding"]
    if any(isinstance(value, bool) or not isinstance(value, float) for value in vector):
        raise InputValidationError(f"{prefix}: embedding values must be floating-point numbers")
    if any(not math.isfinite(value) for value in vector):
        raise InputValidationError(f"{prefix}: embedding values must all be finite")
    try:
        norm = math.sqrt(math.fsum(float(value) * float(value) for value in vector))
    except OverflowError:
        raise InputValidationError(f"{prefix}: embedding vector magnitude overflowed; expected a normalized vector") from None
    if abs(norm - 1.0) > 0.01:
        raise InputValidationError(f"{prefix}: embedding vector must be normalized within 0.01 (norm={norm:.6f})")
    for name in ("page_count", "chunk_index", "page_number"):
        if record[name] < 0:
            raise InputValidationError(f"{prefix}: {name} must be non-negative")
    return record


def validate_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_number, raw in enumerate(stream, start=1):
                if not raw.strip():
                    raise InputValidationError(f"JSONL line {line_number}: blank lines are not allowed")
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise InputValidationError(f"JSONL line {line_number}: malformed JSON ({exc.msg})") from exc
                records.append(validate_record(parsed, line_number))
    except OSError as exc:
        raise InputValidationError(f"Could not read JSONL input {path}: {exc}") from exc
    if not records:
        raise InputValidationError("JSONL input contains no records")
    chunk_ids = [record["chunk_id"] for record in records]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise InputValidationError("JSONL input contains duplicate chunk_id values")
    document_fields = ("source_name", "source_path", "content_sha256", "category", "page_count", "extracted_text")
    documents: dict[str, tuple[Any, ...]] = {}
    for record in records:
        values = tuple(record[field] for field in document_fields)
        previous = documents.setdefault(record["doc_id"], values)
        if previous != values:
            raise InputValidationError(f"JSONL input contains inconsistent document fields for doc_id {record['doc_id']!r}")
    return records


def validate_existing_table_schema(table: str, columns: Iterable[tuple[str, str]]) -> None:
    """Require exact target columns/types; ignore only DESCRIBE metadata rows prefixed by #.

    Delta MERGE uses updateAll/insertAll, so arbitrary extra target columns are unsupported.
    """
    expected = TABLE_COLUMNS[table]
    observed = {}
    for row in columns:
        if len(row) < 2:
            continue
        name, data_type = str(row[0]), str(row[1])
        if name.strip() and not name.strip().startswith("#"):
            observed[name.strip().casefold()] = normalize_spark_type(data_type)
    missing = sorted(set(expected) - observed.keys())
    unexpected = sorted(observed.keys() - set(expected))
    incompatible = sorted(
        f"{name}: expected {kind}, found {observed[name]}"
        for name, kind in expected.items()
        if name in observed and not compatible_type(kind, observed[name])
    )
    if missing or unexpected or incompatible:
        raise ValueError(
            f"Existing table {table} schema mismatch; missing={missing}; "
            f"unexpected={unexpected}; incompatible={incompatible}"
        )


def validate_source_schema(table: str, columns: Iterable[tuple[str, str]], merge_key: str) -> None:
    """Require exact target column names and compatible types in a generated MERGE source."""
    if table not in TABLE_COLUMNS:
        raise ValueError(f"Unknown source table {table!r}")
    expected = TABLE_COLUMNS[table]
    expected_key = MERGE_KEYS[table]
    if merge_key != expected_key:
        raise ValueError(f"Source {table} must use merge key {expected_key!r}, found {merge_key!r}")

    observed_rows = [(str(name), normalize_spark_type(str(data_type))) for name, data_type in columns]
    names = [name for name, _ in observed_rows]
    observed = dict(observed_rows)
    missing = sorted(set(expected) - set(names))
    unexpected = sorted(set(names) - set(expected))
    duplicate_names = sorted({name for name in names if names.count(name) > 1})
    incompatible = sorted(
        f"{name}: expected {kind}, found {observed[name]}"
        for name, kind in expected.items()
        if name in observed and not compatible_type(kind, observed[name])
    )
    if missing or unexpected or duplicate_names or incompatible:
        raise ValueError(
            f"Source {table} schema mismatch; missing={missing}; unexpected={unexpected}; "
            f"duplicate={duplicate_names}; incompatible={incompatible}"
        )
    if merge_key not in names:
        raise ValueError(f"Source {table} is missing merge key {merge_key!r}")


def validate_source_merge_key_uniqueness(table: str, merge_key: str, duplicate_count: int) -> None:
    """Reject a generated MERGE source when its expected key is duplicated."""
    if table not in MERGE_KEYS:
        raise ValueError(f"Unknown source table {table!r}")
    expected_key = MERGE_KEYS[table]
    if merge_key != expected_key:
        raise ValueError(f"Source {table} must use merge key {expected_key!r}, found {merge_key!r}")
    if duplicate_count:
        raise ValueError(f"Source for {table} contains duplicate MERGE key {merge_key}")


def normalize_spark_type(data_type: str) -> str:
    normalized = "".join(data_type.casefold().split())
    if normalized.startswith("array<float>") or normalized.startswith("array<real>"):
        return "array<float>"
    if normalized.startswith("array<double>"):
        return "array<double>"
    aliases = {"integer": "int", "long": "bigint", "bool": "boolean", "varchar": "string"}
    return aliases.get(normalized, normalized)


def compatible_type(expected: str, actual: str) -> bool:
    if expected == actual:
        return True
    if expected == "int":
        return actual == "bigint"
    return False


def require_write_authorization(enabled: bool, confirmation: str, catalog: str, schema: str) -> None:
    expected = f"WRITE {catalog}.{schema}"
    if not enabled or confirmation != expected:
        raise PermissionError(f"Writes are disabled. Enable write mode and set confirmation to exactly: {expected}")
