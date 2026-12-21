"""Generate the 3 synthetic public-demo PDFs for local inspection.

Usage: python scripts/generate_demo_pdfs.py [output-dir]
The deployed demo regenerates identical PDFs at startup from
src/demo/synthetic.py; no binary PDFs are committed to Git.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from demo.synthetic import write_synthetic_pdfs


def main() -> None:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("demo_pdfs")
    for path in write_synthetic_pdfs(output):
        print(path)


if __name__ == "__main__":
    main()
