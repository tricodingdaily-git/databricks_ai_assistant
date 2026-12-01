# Lakehouse AI Knowledge Assistant

A local-first, grounded PDF question-answering application. It extracts and chunks PDFs, generates normalized 384-dimensional `all-MiniLM-L6-v2` embeddings on CPU, indexes them with FAISS, and can persist document records in Databricks Delta Lake. FastAPI and Streamlit provide the API and user interface.

## Status

- Phase 1 — architecture and workspace inspection: complete.
- Phase 2 — Python 3.12.10 (64-bit), project-local runtime, `.venv`, and scaffold: complete.
- Phase 3 — PDF validation, extraction, and chunking: complete.
- Phase 4 — CPU Sentence Transformers, model commit tracking, and incremental SQLite cache: complete.
- Phase 5 — Databricks SDK/Unity Catalog inspection, volume verification, upload, and Delta `MERGE` notebook: implemented; live workspace inspection is blocked because unified authentication is not configured in this environment.
- Phase 6 — FAISS semantic, keyword, and hybrid retrieval: complete.
- Phase 7 — grounded RAG with citations and no-result handling: complete.
- Phase 8 — FastAPI endpoints: complete.
- Phase 9 — Streamlit chat, search, references, and history: complete.
- Phase 10 — documentation and test suite: complete; `25 passed`; real model smoke check produced one normalized 384-dimensional CPU vector.
- Phase 11 — local Git initialized on `main`; GitHub remote is not configured because no repository URL was supplied. No push has been made.

## Quick start (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe scripts\ingest.py --input data\sample_documents
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

The first embedding run downloads the model from Hugging Face into the normal user model cache. It runs on CPU. Add private PDFs locally under `data/sample_documents/`; those documents and generated vectors are ignored by Git.

Set `OPENAI_API_KEY` in `.env` only if you want LLM answer generation. Search and ingestion do not require an API key. Never commit `.env`.

## API

- `GET /health`
- `POST /search` with `{"query":"...", "top_k":5, "category":"optional"}`
- `POST /chat` with `{"question":"...", "top_k":5, "category":"optional"}`
- `GET /documents`
- `GET /documents/{doc_id}`

Interactive API docs are at `/docs` while the API runs.

## Databricks

The configured Databricks target is catalog `workspace`, dedicated schema `ai_agent`, and dedicated volume `ai_documents` at `/Volumes/workspace/ai_agent/ai_documents/`. These are target names only; the integration verifies that they exist and does not create them or fall back to another schema. Inspection is read-only by default. Upload and notebook DDL/DML require explicit write enablement and the exact confirmation `WRITE workspace.ai_agent`. Existing tables are schema-checked and are never overwritten or dropped. Configure `DATABRICKS_HOST`, `DATABRICKS_WAREHOUSE_ID`, and optionally `DATABRICKS_PROFILE` using environment settings or Databricks unified authentication; never put credentials in project files. See [Databricks safe execution](docs/databricks.md).

Before any optional upload, run `python -m scripts.inspect_databricks` to verify the configured target. The SQL Statement Execution API needs a SQL warehouse and Unity Catalog permissions. The only permitted upload destination is the preflight-verified project volume `ai_documents`; local Python does not treat `/Volumes/...` as a local filesystem path, and file transfer uses the Databricks Files API.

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

Last local validation: Python 3.12.10, 64-bit; `25 passed`; Sentence Transformers smoke check resolved model commit `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, vector shape `(1, 384)`, norm `1.000000`. Databricks read-only validation could not start because the Databricks SDK found no configured unified authentication. No catalog/schema/table/volume changes were attempted. See [the end-to-end validation report](docs/end_to_end_validation.md) for the current local/cloud status.

Phase test files: ingestion/chunking (`tests/test_ingestion_processing.py`), embedding (`tests/test_embedding.py`), Databricks guards (`tests/test_databricks.py`, mocked), retrieval (`tests/test_retrieval.py`), grounding (`tests/test_rag.py`), and API (`tests/test_api.py`). The full suite is the final regression check.
