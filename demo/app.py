"""Streamlit Community Cloud entrypoint for the public synthetic demo.

Deploy this file (demo/app.py) so Community Cloud picks up
demo/requirements.txt beside it. Synthetic documents plus one capped session-only upload,
extractive cited answers, no LLM key. See docs/streamlit_demo.md.
"""

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("LAKEHOUSE_DEMO_MODE", "public")

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_spec = importlib.util.spec_from_file_location(
    "lakehouse_streamlit_app", _ROOT / "app" / "streamlit_app.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

if __name__ == "__main__":
    _module.main()
