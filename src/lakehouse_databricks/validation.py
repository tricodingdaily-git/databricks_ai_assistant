"""Pure local validation shared by the Databricks ingestion path and its tests."""

from __future__ import annotations

import json
import hashlib
import math
import re
from pathlib import Path
from typing import Any, Iterable

from ingestion.identity import LogicalPathError, normalize_source_path


class InputValidationError(ValueError):
    """Raised when an exported JSONL record is unsafe to process."""


REQUIRED_INPUT_TYPES = {
    "doc_id": str, "source_name": str, "source_path": str, "content_sha256": str,
    "page_count": int, "extracted_text": str, "chunk_id": str,
    "chunk_index": int, "page_number": int, "chunk_text": str, "model_version": str,
    "dimension": int, "embedding": list,
}

TABLE_COLUMNS = {
    "ai_docs_bronze": {
        "version_id": "string", "doc_id": "string", "source_name": "string", "source_path": "string",
        "content_sha256": "string", "category": "string", "ingested_at": "timestamp",
    },
    "ai_docs_silver": {
        "version_id": "string", "doc_id": "string", "source_name": "string", "content_sha256": "string",
        "category": "string", "page_count": "int", "extracted_text": "string",
        "processed_at": "timestamp",
    },
    "ai_docs_chunks": {
        "chunk_id": "string", "doc_id": "string", "version_id": "string", "chunk_index": "int",
        "page_number": "int", "chunk_text": "string", "category": "string",
        "source_name": "string",
    },
    "ai_docs_embeddings": {
        "embedding_id": "string", "chunk_id": "string", "model_version": "string", "dimension": "int",
        "embedding": "array<float>",
    },
    "ai_docs_gold": {
        "doc_id": "string", "version_id": "string", "content_sha256": "string",
        "source_name": "string", "category": "string",
        "chunk_count": "bigint", "quality_pass": "boolean", "refreshed_at": "timestamp",
    },
}

MERGE_KEYS = {
    "ai_docs_bronze": "version_id", "ai_docs_silver": "version_id",
    "ai_docs_chunks": "chunk_id", "ai_docs_embeddings": "embedding_id",
    "ai_docs_gold": "doc_id",
}

# Foreign-key relationships in the reviewed five-table contract.
PREFLIGHT_RELATIONSHIPS = (
    ("ai_docs_silver", "doc_id, version_id", "ai_docs_bronze", "doc_id, version_id"),
    ("ai_docs_chunks", "doc_id, version_id", "ai_docs_silver", "doc_id, version_id"),
    ("ai_docs_embeddings", "chunk_id", "ai_docs_chunks", "chunk_id"),
    ("ai_docs_gold", "doc_id, version_id", "ai_docs_silver", "doc_id, version_id"),
)

# Spark-inferred types for the JSONL the exporter writes. Optional fields are
# always emitted by the current exporter, but older exports may omit them.
REQUIRED_INPUT_SPARK_TYPES = {
    "doc_id": "string", "source_name": "string", "source_path": "string",
    "content_sha256": "string", "category": "string", "page_count": "int",
    "extracted_text": "string", "chunk_id": "string", "chunk_index": "int",
    "page_number": "int", "chunk_text": "string", "model_version": "string",
    "dimension": "int", "embedding": "array",
}
OPTIONAL_INPUT_SPARK_TYPES = {
    "version_id": "string", "embedding_id": "string", "document_chunk_count": "int",
}

__all__ = [
    "InputValidationError", "MERGE_KEYS", "OPTIONAL_INPUT_SPARK_TYPES",
    "PREFLIGHT_RELATIONSHIPS", "REQUIRED_INPUT_SPARK_TYPES", "REQUIRED_INPUT_TYPES",
    "TABLE_COLUMNS", "compatible_type", "input_type_ok", "normalize_spark_type",
    "require_write_authorization", "validate_existing_table_schema",
    "validate_input_schema", "validate_jsonl", "validate_record",
    "validate_source_merge_key_uniqueness", "validate_source_schema",
    "validate_sql_identifier",
]


def input_type_ok(field_name: str, expected: str, actual: str) -> bool:
    """Whether a Spark-inferred JSONL field type matches the export contract."""
    actual = actual.casefold()
    if field_name == "category" and actual in {"void", "null"}:
        # Spark infers an all-null optional category column as NullType.
        return True
    if expected == "int":
        return actual in {"int", "bigint"}
    if expected == "array":
        return actual in {"array<float>", "array<double>"}
    return expected == actual


def validate_input_schema(actual_types: dict[str, str]) -> tuple[list[str], list[str]]:
    """Return (missing, incompatible) for exporter-shaped JSONL field types.

    ``actual_types`` maps casefolded field names to Spark ``simpleString``
    types. Required and present-optional fields are both checked; this is
    the exact check the Databricks notebook runs before any other input
    validation, so the optional-field branch cannot regress untested.
    """
    normalized = {name.casefold(): kind.casefold() for name, kind in actual_types.items()}
    missing = sorted(set(REQUIRED_INPUT_SPARK_TYPES) - normalized.keys())
    incompatible = [
        f"{name}: expected {kind}, found {normalized[name]}"
        for name, kind in REQUIRED_INPUT_SPARK_TYPES.items()
        if name in normalized and not input_type_ok(name, kind, normalized[name])
    ]
    incompatible.extend(
        f"{name}: expected {kind}, found {normalized[name]}"
        for name, kind in OPTIONAL_INPUT_SPARK_TYPES.items()
        if name in normalized and not input_type_ok(name, kind, normalized[name])
    )
    return missing, incompatible


def validate_sql_identifier(value: str) -> str:
    """Return a safely quoted single SQL identifier; reject arbitrary SQL text."""
    if not value or not (value[0].isalpha() or value[0] == "_") or not all(
        char.isalnum() or char == "_" for char in value
    ):
        raise ValueError(f"Invalid SQL identifier {value!r}")
    return f"`{value}`"


def validate_record(record: Any, line_number: int) -> dict[str, Any]:
    prefix = f"JSONL line {line_number}"
    if not isinstance(record, dict):
        raise InputValidationError(f"{prefix}: expected a JSON object")
    version_supplied = "version_id" in record
    missing = sorted((set(REQUIRED_INPUT_TYPES) | {"category"}) - record.keys())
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
    if record.get("category") is not None and not isinstance(record["category"], str):
        raise InputValidationError(f"{prefix}: field 'category' must be str or null")
    for name in ("source_name", "content_sha256", "model_version"):
        if not record[name].strip():
            raise InputValidationError(f"{prefix}: {name} must be non-empty")
    if not re.fullmatch(r"[0-9a-f]{64}", record["content_sha256"]):
        raise InputValidationError(f"{prefix}: content_sha256 must be a lowercase SHA-256 hex digest")
    chunk_count = record.get("document_chunk_count")
    if chunk_count is not None and (isinstance(chunk_count, bool) or not isinstance(chunk_count, int)):
        raise InputValidationError(f"{prefix}: document_chunk_count must be an integer")
    if version_supplied and (chunk_count is None or chunk_count <= 0):
        raise InputValidationError(f"{prefix}: versioned records require a positive document_chunk_count")
    if "version_id" in record and (not isinstance(record["version_id"], str) or not record["version_id"].strip()):
        raise InputValidationError(f"{prefix}: field 'version_id' must be a non-empty str")
    if not record.get("version_id"):
        record = dict(record)
        record["version_id"] = hashlib.sha256(
            f"{record['doc_id']}:{record['content_sha256']}".encode("utf-8")).hexdigest()
    expected_version = hashlib.sha256(
        f"{record['doc_id']}:{record['content_sha256']}".encode("utf-8")).hexdigest()
    if record["version_id"] != expected_version:
        raise InputValidationError(f"{prefix}: version_id does not match doc_id and content_sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", record["version_id"]):
        raise InputValidationError(f"{prefix}: version_id must be a lowercase SHA-256 hex digest")
    if version_supplied:
        expected_chunk = hashlib.sha256(
            f"{record['doc_id']}:{record['version_id']}:{record['page_number']}:{record['chunk_index']}:{record['chunk_text']}".encode("utf-8")
        ).hexdigest()
        if record["chunk_id"] != expected_chunk:
            raise InputValidationError(f"{prefix}: chunk_id does not match its document version and chunk content")
    if version_supplied:
        try:
            canonical_path = normalize_source_path(record["source_path"])
        except LogicalPathError as exc:
            raise InputValidationError(f"{prefix}: source_path is invalid: {exc}") from exc
        expected_doc_id = hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()
        if record["source_path"] != canonical_path or record["doc_id"] != expected_doc_id:
            raise InputValidationError(f"{prefix}: doc_id/source_path do not match the canonical logical path")
    if "embedding_id" in record:
        expected_embedding_id = hashlib.sha256(
            f"{record['chunk_id']}:{record['model_version']}".encode("utf-8")).hexdigest()
        if record["embedding_id"] != expected_embedding_id:
            raise InputValidationError(f"{prefix}: embedding_id does not match chunk_id and model_version")
    else:
        record = dict(record)
        record["embedding_id"] = hashlib.sha256(
            f"{record['chunk_id']}:{record['model_version']}".encode("utf-8")).hexdigest()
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
    for name in ("chunk_index",):
        if record[name] < 0:
            raise InputValidationError(f"{prefix}: {name} must be non-negative")
    if record["page_count"] <= 0 or record["page_number"] <= 0:
        raise InputValidationError(f"{prefix}: page_count and page_number must be positive")
    if record["page_number"] > record["page_count"]:
        raise InputValidationError(f"{prefix}: page_number exceeds page_count")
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
    embedding_ids = [record["embedding_id"] for record in records]
    if len(embedding_ids) != len(set(embedding_ids)):
        raise InputValidationError("JSONL input contains duplicate embedding_id values")
    versioned_chunk_indexes = [(record["doc_id"], record["version_id"], record["chunk_index"])
                               for record in records if "version_id" in record and "document_chunk_count" in record]
    if len(versioned_chunk_indexes) != len(set(versioned_chunk_indexes)):
        raise InputValidationError("JSONL input contains duplicate chunk_index values for a document version")
    document_fields = ("source_name", "source_path", "content_sha256", "category", "page_count", "extracted_text")
    documents: dict[tuple[str, str], tuple[Any, ...]] = {}
    for record in records:
        values = tuple(record[field] for field in document_fields)
        identity = (record["doc_id"], record["version_id"])
        previous = documents.setdefault(identity, values)
        if previous != values:
            raise InputValidationError(f"JSONL input contains inconsistent document fields for version {identity[1]!r}")
    versions_per_document: dict[str, set[str]] = {}
    for record in records:
        versions_per_document.setdefault(record["doc_id"], set()).add(record["version_id"])
    if any(len(versions) != 1 for versions in versions_per_document.values()):
        raise InputValidationError("JSONL input contains more than one version for a logical document")
    observed_counts: dict[tuple[str, str], int] = {}
    expected_counts: dict[tuple[str, str], int] = {}
    for record in records:
        key = (record["doc_id"], record["version_id"])
        observed_counts[key] = observed_counts.get(key, 0) + 1
        if "document_chunk_count" in record:
            previous_count = expected_counts.setdefault(key, record["document_chunk_count"])
            if previous_count != record["document_chunk_count"]:
                raise InputValidationError("JSONL has inconsistent document_chunk_count values")
    for key, expected_count in expected_counts.items():
        if observed_counts[key] != expected_count:
            raise InputValidationError(
                f"JSONL is incomplete for document version {key[1]!r}: "
                f"expected {expected_count} chunks, found {observed_counts[key]}")
        indexes = sorted(index for doc_id, version_id, index in versioned_chunk_indexes
                         if (doc_id, version_id) == key)
        if indexes != list(range(expected_count)):
            raise InputValidationError(f"JSONL chunk indexes are incomplete for document version {key[1]!r}")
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
