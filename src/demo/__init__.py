"""Public synthetic demo package (no real documents, no LLM key)."""

from demo.service import DemoService, DeterministicHashingEmbedder, build_demo_service
from demo.synthetic import SAMPLE_QUESTIONS, SYNTHETIC_DOCUMENTS, write_synthetic_pdfs

__all__ = [
    "SAMPLE_QUESTIONS",
    "SYNTHETIC_DOCUMENTS",
    "DemoService",
    "DeterministicHashingEmbedder",
    "build_demo_service",
    "write_synthetic_pdfs",
]
