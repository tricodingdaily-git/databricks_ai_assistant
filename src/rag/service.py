from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from retrieval.faiss_store import SearchResult
from retrieval.hybrid import HybridRetriever

NO_EVIDENCE = "I couldn't find relevant information in the indexed documents to answer that."
UNGROUNDED_ANSWER = "The answer could not be grounded in the retrieved document excerpts."


class AnswerGenerator(Protocol):
    def generate(self, question: str, context: str) -> str: ...


class OpenAIAnswerGenerator:
    def __init__(self, api_key: str | None, model: str = "gpt-4o-mini") -> None:
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY to enable generated answers")
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, question: str, context: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": (
                    "Answer only from the supplied document excerpts. If they do not support an answer, "
                    "say that the documents do not provide enough information. Cite supporting excerpts "
                    "using their bracketed reference labels, for example [1]. Do not invent citations."
                )},
                {"role": "user", "content": f"Question: {question}\n\nDocument excerpts:\n{context}"},
            ],
        )
        return (response.choices[0].message.content or "").strip()


@dataclass(frozen=True)
class ChatResponse:
    answer: str
    references: list[SearchResult]


class RAGService:
    def __init__(self, retriever: HybridRetriever, generator: AnswerGenerator | None) -> None:
        self.retriever = retriever
        self.generator = generator

    def answer(self, question: str, *, top_k: int = 5, category: str | None = None) -> ChatResponse:
        references = self.retriever.search(question, top_k=top_k, category=category)
        if not references:
            return ChatResponse(NO_EVIDENCE, [])
        if self.generator is None:
            raise RuntimeError("No LLM provider is configured; set OPENAI_API_KEY to enable chat")
        context = "\n\n".join(
            f"[{index}] Source: {item.source_name}, page {item.page_number or 'unknown'}\n{item.text}"
            for index, item in enumerate(references, start=1)
        )
        answer = self.generator.generate(question, context)
        answer = answer.strip()
        labels = [int(value) for value in re.findall(r"\[(\d+)\]", answer)]
        if not answer or not labels or any(label < 1 or label > len(references) for label in labels):
            return ChatResponse(UNGROUNDED_ANSWER, references)
        return ChatResponse(answer, references)
