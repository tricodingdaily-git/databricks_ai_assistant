"""Regression: public demo must import without faiss/fastapi/openai.

Streamlit Community Cloud installs only demo/requirements.txt (slim, no
faiss). The demo path previously crashed with ModuleNotFoundError because
rag.service imported SearchResult from retrieval.faiss_store, which
imported faiss at module level.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_SCRIPT = """
import sys

# Simulate Community Cloud: heavy optional deps are not installed.
for name in ("faiss", "fastapi", "openai"):
    sys.modules[name] = None

sys.path.insert(0, "src")
sys.path.insert(0, "app")

import demo.service  # noqa: F401
import rag.service  # noqa: F401
import retrieval.hybrid  # noqa: F401
import retrieval.types  # noqa: F401
import streamlit_app  # noqa: F401

# FaissVectorStore still importable; only constructing it needs faiss.
from retrieval.faiss_store import FaissVectorStore, SearchResult  # noqa: F401

try:
    FaissVectorStore()
except ModuleNotFoundError as exc:
    assert "faiss-cpu" in str(exc), exc
else:
    raise AssertionError("FaissVectorStore should require faiss")

print("demo imports OK without faiss/fastapi/openai")
"""


def test_demo_import_graph_without_heavy_deps() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "demo imports OK" in result.stdout
