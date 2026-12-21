from lakehouse_databricks.reporting import (
    FAILURE_METRICS,
    REQUIRED_INPUT_FIELDS,
    aggregate_input_metrics,
    failure_status,
    format_input_metrics,
    input_count_status,
    source_count_status,
    table_status,
    validation_status,
)


def metrics(**updates):
    result = {
        "total_records": 3,
        "unique_documents": 2,
        "unique_chunks": 2,
        "duplicate_chunk_id_count": 1,
        "required_field_failures": 0,
        "invalid_embedding_count": 0,
        "dimension_failure_count": 0,
        "normalization_failure_count": 0,
        "document_metadata_inconsistency_count": 0,
    }
    result.update(updates)
    return result


def test_reporting_formats_record_document_chunk_and_duplicate_counts():
    lines = format_input_metrics(metrics())

    assert "Total JSONL records: 3 [PASS]" in lines
    assert "Unique document count: 2 [PASS]" in lines
    assert "Unique chunk count: 2 [PASS]" in lines
    assert "Duplicate chunk ID count: 1 [FAIL]" in lines
    assert "Input validation status: FAIL" in lines


def test_missing_table_does_not_invent_a_target_row_count():
    assert table_status(False) == "MISSING"
    assert table_status(None) == "UNKNOWN"
    assert source_count_status(None) == "UNKNOWN"
    assert source_count_status(0) == "PASS"


def test_empty_input_reports_failure_not_pass():
    empty = metrics(
        total_records=0,
        unique_documents=0,
        unique_chunks=0,
        duplicate_chunk_id_count=0,
    )
    lines = format_input_metrics(empty)

    assert "Total JSONL records: 0 [FAIL]" in lines
    assert "Unique document count: 0 [PASS]" in lines
    assert "Unique chunk count: 0 [PASS]" in lines
    assert "Input validation status: FAIL" in lines


def test_invalid_embedding_counts_are_reported_as_failures():
    invalid = metrics(invalid_embedding_count=1, dimension_failure_count=1,
                      normalization_failure_count=1)
    lines = format_input_metrics(invalid)

    assert "Invalid embedding count: 1 [FAIL]" in lines
    assert "Embedding dimension failures: 1 [FAIL]" in lines
    assert "Embedding normalization failures: 1 [FAIL]" in lines
    assert validation_status(invalid) == "FAIL"


def test_unmeasured_reporting_fields_remain_unknown():
    lines = format_input_metrics(None)

    assert "Total JSONL records: UNKNOWN [UNKNOWN]" in lines
    assert "Unique document count: UNKNOWN [UNKNOWN]" in lines
    assert "Duplicate chunk ID count: UNKNOWN [UNKNOWN]" in lines
    assert "Input validation status: UNKNOWN" in lines
    assert validation_status(None) == "UNKNOWN"
    assert failure_status(None) == "UNKNOWN"
    assert input_count_status(None) == "UNKNOWN"


def test_status_helpers_report_pass_fail_unknown_accurately():
    passed = metrics(duplicate_chunk_id_count=0)

    assert validation_status(passed) == "PASS"
    assert validation_status(passed | {"invalid_embedding_count": 1}) == "FAIL"
    assert validation_status(passed | {"invalid_embedding_count": None}) == "UNKNOWN"
    assert validation_status(passed, schema_valid=False) == "FAIL"
    assert failure_status(0) == "PASS"
    assert failure_status(2) == "FAIL"
    assert input_count_status(0) == "FAIL"
    assert table_status(True) == "PASS"


def test_notebook_aggregation_uses_spark_count_and_distinct_aggregations():
    source = aggregate_input_metrics.__code__.co_names

    assert "agg" in source
    assert "countDistinct" in source
    assert "groupBy" in source
    assert set(FAILURE_METRICS) == {
        "required_field_failures",
        "invalid_embedding_count",
        "dimension_failure_count",
        "normalization_failure_count",
        "duplicate_chunk_id_count",
        "document_metadata_inconsistency_count",
    }


def test_optional_category_is_not_a_required_input_field():
    assert "category" not in REQUIRED_INPUT_FIELDS
