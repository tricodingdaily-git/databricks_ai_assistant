"""Provider-specific relevance thresholds (calibrated 21 Dec 2026).

Evidence: synthetic labelled set vs databricks-bge-large-en — relevant
top scores 0.57-0.78, unrelated 0.39-0.41. The MiniLM default (0.25)
would pass unrelated chunks on BGE; 0.50 separates the observed ranges.
"""
from rag.service import (
    BGE_MIN_SEMANTIC_SCORE,
    DEFAULT_MIN_SEMANTIC_SCORE,
    min_semantic_score_for_model,
)


def test_bge_models_use_higher_threshold():
    assert min_semantic_score_for_model("databricks-bge-large-en") == BGE_MIN_SEMANTIC_SCORE
    assert BGE_MIN_SEMANTIC_SCORE == 0.50


def test_minilm_and_unknown_models_keep_default():
    assert min_semantic_score_for_model("sentence-transformers/all-MiniLM-L6-v2") == DEFAULT_MIN_SEMANTIC_SCORE
    assert min_semantic_score_for_model("some/other-model") == DEFAULT_MIN_SEMANTIC_SCORE
    assert DEFAULT_MIN_SEMANTIC_SCORE == 0.25


def test_bge_threshold_separates_observed_ranges():
    # Observed unrelated max 0.4111 < gate < observed relevant min 0.5685.
    assert 0.4111 < BGE_MIN_SEMANTIC_SCORE < 0.5685
