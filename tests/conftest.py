from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from ingestion.pdf import ExtractedDocument
from processing.chunking import TextChunk


@dataclass
class FakeEmbedder:
    model_version: str = "fake-384-v1"
    calls: int = 0

    def encode(self, texts):
        self.calls += 1
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        for i, text in enumerate(texts):
            if "lake" in text.casefold() or "water" in text.casefold():
                vectors[i, 0] = 1.0
            elif "finance" in text.casefold() or "revenue" in text.casefold():
                vectors[i, 1] = 1.0
            else:
                vectors[i, 2] = 1.0
        return vectors


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def sample_document(tmp_path):
    return ExtractedDocument("doc-1", "guide.pdf", str(tmp_path / "guide.pdf"), "sha-1",
                             ("Lakehouse stores data in Delta tables. " * 30, "Revenue is reported each quarter."), "guide")


@pytest.fixture
def sample_chunks(sample_document):
    from processing.chunking import chunk_document
    return chunk_document(sample_document, chunk_size=100, overlap=15)
