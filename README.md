# Lakehouse AI Knowledge Assistant

A local-first, grounded PDF question-answering application. It extracts and chunks PDFs, generates normalized 384-dimensional `all-MiniLM-L6-v2` embeddings on CPU, indexes them with FAISS, and can persist document records in Databricks Delta Lake. FastAPI and Streamlit provide the API and user interface.

## Status

- Local ingestion, versioned identity, embeddings, FAISS retrieval, grounded RAG, FastAPI, and Streamlit are implemented.
- The Phase 2 hybrid-identity and five-table data contract are documented in [the project roadmap](DATABRICKS_LAKEHOUSE_AI_PROJECT_ROADMAP.md). Local implementation and the full test suite are verified; the design review gate and any Databricks deployment remain pending.
- Databricks inspection evidence in [the validation report](docs/end_to_end_validation.md) is historical (2026-12-01); current workspace state and permissions have not been refreshed. No upload or Delta write has been performed.
- Current local validation (2026-12-19): `118 passed`; `pip check` reports no broken requirements. See the validation report for checks that could not run in this environment.
- Branch: `main`; `origin` is configured. Current work is uncommitted, and nothing has been pushed.
## Quick start (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe scripts\ingest.py --input data\sample_documents
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

The first embedding run downloads the model from Hugging Face into the normal user model cache. It runs on CPU. Add private PDFs locally under `data/sample_documents/`; those documents and generated vectors are ignored by Git.

Document IDs use a portable logical path, namespaced by the input directory name by default. If you ingest multiple roots with the same folder name, use a distinct stable `--namespace` for each root or configure `SOURCE_NAMESPACE`. Windows/POSIX separators and Unicode normalization are canonicalized; case-only path collisions and symbolic-link PDFs are rejected. `content_sha256` identifies PDF bytes, `version_id` identifies a document version, and chunk IDs include that version. Existing legacy SQLite rows are adopted only when their original PDF is present under the selected root and its bytes still match. JSONL export refuses any unmigrated absolute-path records.

Each new JSONL row carries the expected chunk count for its document version. Validation rejects incomplete batches before export or notebook writes. FAISS indexes carry an embedding model/revision manifest and are kept as separate generations; searches reject a model mismatch, and previous generations remain available for rollback. Model revisions that cannot resolve to an immutable commit are rejected.

Set `OPENAI_API_KEY` in `.env` only if you want LLM answer generation. Search and ingestion do not require an API key. Never commit `.env`.

## Public demo (synthetic, no LLM key)

A public Streamlit demo is built but **not deployed yet**: three fictional
Acme Widgets PDFs (HR policy, IT runbook, finance SOP) generated at startup,
extractive answers quoted with citations, uploads disabled, per-session
question cap, and no OpenAI/Databricks key. Entrypoint `demo/app.py` with
slim `demo/requirements.txt`; deploy steps for Streamlit Community Cloud are
in [docs/streamlit_demo.md](docs/streamlit_demo.md). Run it locally with
`streamlit run demo/app.py` after installing `demo/requirements.txt`
(first run downloads MiniLM). Generate the synthetic PDFs for inspection
with `python scripts/generate_demo_pdfs.py`.

## API

Protected endpoints require an `X-API-Key` header matching `API_KEY` in `.env` (or `Authorization: Bearer <key>`); without a configured key they fail closed with 503. `GET /health` is public. `/documents` returns summaries only, never extracted page text. Chat/search are rate-limited and `top_k` is capped at 10.

- `GET /health`
- `POST /search` with `{"query":"...", "top_k":5, "category":"optional"}`
- `POST /chat` with `{"question":"...", "top_k":5, "category":"optional"}`
- `GET /documents`
- `GET /documents/{doc_id}`

Interactive API docs are at `/docs` while the API runs.

## Databricks

The configured Databricks target is catalog `tricodingdaily`, dedicated schema `lakehouse_ai`, and dedicated volume `landing` at `/Volumes/tricodingdaily/lakehouse_ai/landing/`. These are target names only; the integration verifies that they exist and does not create them or fall back to another schema. Inspection is read-only by default. Upload and notebook DDL/DML require explicit write enablement and the exact confirmation `WRITE tricodingdaily.lakehouse_ai`. Existing tables are schema-checked and are never overwritten or dropped. Configure `DATABRICKS_HOST`, `DATABRICKS_WAREHOUSE_ID`, and optionally `DATABRICKS_PROFILE` using environment settings or Databricks unified authentication; never put credentials in project files. See [Databricks safe execution](docs/databricks.md).

Before any optional upload, run `python -m scripts.inspect_databricks` to verify the configured target. The SQL Statement Execution API needs a SQL warehouse and Unity Catalog permissions. The only permitted upload destination is the preflight-verified project volume `landing`; local Python does not treat `/Volumes/...` as a local filesystem path, and file transfer uses the Databricks Files API.

For Databricks Git folders: create a Git folder in the workspace UI and clone this GitHub repository. Keep reusable code in `src/` and notebooks in `notebooks/`. Pull before notebook work, commit and push through the Databricks Git UI when the workspace copy is authoritative. Avoid editing the same file simultaneously in VS Code and Databricks. GitHub push is intentionally not automated.

## Repository layout

```text
app/                 Streamlit interface
src/                 ingestion, processing, embedding, Databricks, retrieval, RAG, API, config
notebooks/           Databricks setup and ingestion notebook
data/                local input and generated artifacts (ignored)
tests/               unit and API tests
scripts/             ingestion and Databricks inspection commands
docs/                architecture and operations notes
```

## Validation

Run `.\.venv\Scripts\python.exe -m pytest -q`. Unit tests use synthetic PDFs and fake embedders/providers; they do not require Databricks credentials or download the real model. A real-model smoke check can be run with `.\.venv\Scripts\python.exe scripts\smoke_embedding.py` once the model is available.

Latest recorded real-model smoke check (2026-11-30): Sentence Transformers resolved model commit `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, vector shape `(1, 384)`, norm `1.000000`. The current Databricks CLI could not be run in this environment; current authentication and workspace state are therefore unverified. No catalog/schema/table/volume changes were attempted. See [the end-to-end validation report](docs/end_to_end_validation.md) for dates and limits.

Phase test files: ingestion/chunking (`tests/test_ingestion_processing.py`), embedding (`tests/test_embedding.py`), Databricks guards (`tests/test_databricks.py`, mocked), retrieval (`tests/test_retrieval.py`), grounding (`tests/test_rag.py`), and API (`tests/test_api.py`). The full suite is the final regression check.
