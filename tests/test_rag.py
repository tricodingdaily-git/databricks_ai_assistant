from rag.service import NO_EVIDENCE, UNGROUNDED_ANSWER, RAGService
from retrieval.faiss_store import SearchResult


class FakeRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, *args, **kwargs):
        return self.results


class FakeGenerator:
    def __init__(self):
        self.context = None

    def generate(self, question, context):
        self.context = context
        return "The records are in Delta Lake [1]."


def test_rag_uses_retrieved_context_and_returns_citations():
    reference = SearchResult("c1", "d1", "Records are stored in Delta Lake.", "lake.pdf", "/lake.pdf", "data", 0, 2, 0.91)
    generator = FakeGenerator()
    response = RAGService(FakeRetriever([reference]), generator).answer("Where are records stored?")
    assert '[1] <excerpt id="1" source="lake.pdf" page="2">' in generator.context
    assert "Delta Lake" in response.answer
    assert response.references == [reference]


def test_rag_no_results_returns_safe_response_without_llm_call():
    response = RAGService(FakeRetriever([]), None).answer("Unsupported question")
    assert response.answer == NO_EVIDENCE
    assert response.references == []


def test_rag_with_results_requires_configured_llm():
    reference = SearchResult("c1", "d1", "Evidence", "x.pdf", "/x.pdf", None, 0, 1, 0.8)
    import pytest
    with pytest.raises(RuntimeError, match="No LLM provider"):
        RAGService(FakeRetriever([reference]), None).answer("question")


def test_rag_rejects_missing_or_invalid_citation():
    reference = SearchResult("c1", "d1", "Evidence", "x.pdf", "/x.pdf", None, 0, 1, 0.8)

    class UncitedGenerator:
        def generate(self, question, context):
            return "This answer has no reference."

    response = RAGService(FakeRetriever([reference]), UncitedGenerator()).answer("question")
    assert response.answer == UNGROUNDED_ANSWER
