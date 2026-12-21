"""Public demo package: synthetic docs + capped session upload, no LLM key."""

from demo.service import DemoService, DeterministicHashingEmbedder, build_demo_service
from demo.synthetic import SAMPLE_QUESTIONS, SYNTHETIC_DOCUMENTS, write_synthetic_pdfs
from demo.upload import DemoUploadError, process_upload

__all__ = [
    "SAMPLE_QUESTIONS",
    "SYNTHETIC_DOCUMENTS",
    "DemoService",
    "DemoUploadError",
    "DeterministicHashingEmbedder",
    "build_demo_service",
    "process_upload",
    "write_synthetic_pdfs",
]
