# End-to-end validation report

**Run date:** 2026-11-30  
**Workspace:** `C:\freelance_project\ai_agent`  
**Python:** 3.12.10, 64-bit  
**Git branch:** `main`

## Status summary

| Area | Status | Evidence / limit |
|---|---|---|
| Local API and UI startup | Locally tested | FastAPI `/health` returned HTTP 200 with an index; Streamlit `/_stcore/health` returned HTTP 200. |
| PDF ingestion, extraction, chunking | Locally tested | One synthetic PDF extracted (1 page, 299 characters) and produced 1 chunk. |
| Invalid document handling | Locally tested | Wrong extension, invalid PDF header, and missing EOF marker were rejected. A malformed file initially stalled `pypdf`; a pre-parse EOF check was added and retested. |
| Embedding generation | Locally tested | CPU `all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, shape `(1, 384)`, norm `1.000000`. |
| FAISS semantic retrieval | Locally tested | Real model and local FAISS index returned the synthetic source; observed cosine score `0.5170` for a validation query. |
| Keyword and hybrid retrieval | Locally tested | Keyword score `0.6667`; API `/search` returned the synthetic source with an RRF score of `0.016393`. RRF values are ranking scores, not cosine similarity. |
| RAG context and citations | Locally tested with a deterministic provider | A local API `TestClient` used the real retriever and a fake provider; response cited `[1]` and returned the matching PDF/page reference. |
| No-result behavior | Locally tested | `/chat` with a non-matching category returned the safe no-evidence response and no references. |
| Real LLM provider | Unverified | No `OPENAI_API_KEY` is configured. The running default `/chat` returned HTTP 503 for a matching document, as designed. No external LLM request was made. |
| PDF upload UI/API | Not implemented / unverified | Code inspection found no FastAPI upload route and no Streamlit file picker. Validation used the documented local ingestion CLI. No feature was added. |
| Databricks authentication/connectivity | Unverified | No CLI, user `.databrickscfg`, workspace host, profile, token, client ID/secret, or warehouse ID was present. SDK default authentication failed before a workspace request. |
| Catalogs, schemas, volumes, permissions | Unverified | Could not query the workspace. No cloud DDL, upload, or table operation was attempted. |
| Local-to-cloud transfer and Delta records | Unverified | No authenticated workspace or verified volume was available; Delta tables were not read or written. |
| Databricks semantic retrieval / cloud-grounded answers | Unverified | Depends on the untested transfer and Delta path. Current semantic retrieval is local FAISS. |
| GitHub remote / push | Unverified / not configured | Local `main` history is present; no `origin` URL was configured and no push was made. |

## Local procedure and results

The README commands were used with the project-local Python executable. A synthetic PDF and a truncated test PDF were written only under ignored `data/sample_documents/`. The malformed fixture was removed after validation; the valid synthetic PDF remains ignored for repeatable local checks.

```powershell
.\.venv\Scripts\python.exe scripts\ingest.py --input data\sample_documents --category validation
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Observed ingestion output:

```text
Indexed source: synthetic_lakehouse_validation.pdf (1 chunks)
Skipped truncated_validation.pdf: PDF is truncated or missing its EOF marker
files_found=2 documents_ingested=1 files_rejected=1 chunks_indexed=1
```

Local checks completed:

- `GET http://127.0.0.1:8000/health` — HTTP 200, `status=ok`, `index_available=true`.
- `GET http://127.0.0.1:8501/_stcore/health` — HTTP 200, `ok`.
- `GET /documents` — returned the synthetic document metadata and extracted text.
- `POST /search` — hybrid retrieval returned the synthetic source and score.
- Direct FAISS semantic and keyword searches returned the same source.
- RAG route with real retrieval and a deterministic test provider returned a cited answer and source metadata.
- Default `/chat` with a matching source returned HTTP 503 because no provider key is configured; no external call was made.
- Default `/chat` with a category that matches nothing returned HTTP 200, the no-evidence answer, and an empty reference list.
- Invalid extension, invalid header, and truncated PDF checks rejected input before indexing.
- Full suite: **25 passed**. `pip check`: **No broken requirements found**.

## Git and artifact review

- `main` was clean before the PDF validation fix. No remote is set.
- The workspace scan found no token-shaped strings or populated secret environment assignments. The tracked `.env.example` contains variable placeholders only.
- No PDFs, model weights, FAISS index, NumPy arrays, or SQLite databases are tracked. The generated SQLite/FAISS artifacts under `data/generated/` and the synthetic PDF are ignored by Git. Hugging Face cached model weights live outside this repository in the user's profile cache.
- GitHub repository name alone does not identify an owner or clone URL, so `origin` was left unset. Nothing was pushed.

## Databricks configuration and Free Edition compatibility

The local environment had no Databricks CLI or `~/.databrickscfg`; the common host/profile/token/client-credential/warehouse environment variables were absent. `WorkspaceClient()` reported that it could not configure default authentication. This means catalog names, schema names, volumes, privileges, and existing table schemas are **not observed** in this run. The configured project target remains `workspace.default` in code, but its existence and access were not verified here. No existing table was modified or deleted.

The current official Free Edition documentation describes serverless-only compute, one SQL warehouse up to 2X-Small, quota limits, and Unity Catalog enabled by default for Free Edition workspaces. The application uses local FAISS and does not depend on Databricks AI Search direct vector access. Unity Catalog volumes require Unity Catalog-enabled compute and a SQL warehouse or supported Databricks Runtime. These constraints appear compatible with the intended SQL Statement Execution + Unity Catalog Delta/volume workflow, but actual workspace availability and permissions remain unverified. [Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations) · [Free Edition Unity Catalog tutorial](https://docs.databricks.com/aws/en/getting-started/dataframes) · [Unity Catalog requirements](https://docs.databricks.com/aws/en/data-governance/unity-catalog/requirements) · [Volumes](https://docs.databricks.com/aws/en/volumes)

For secure user authentication, install the [official Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/install) and use browser-based OAuth U2M; the CLI stores/manages short-lived credentials for its profile. Do not send or paste tokens into this repository or chat. Once the workspace URL is known, configure a named profile, for example:

```powershell
databricks auth login --host https://<workspace-url> --profile lakehouse-ai
databricks auth profiles
$env:DATABRICKS_PROFILE = 'lakehouse-ai'
$env:DATABRICKS_WAREHOUSE_ID = '<SQL-warehouse-id>'
```

The workspace URL and SQL warehouse ID are still needed. After authentication, the next step is read-only inspection with `scripts/inspect_databricks.py`; only after reviewing actual objects and permissions should volume upload or Delta `MERGE` be attempted. OAuth U2M setup details: [Databricks CLI authentication](https://docs.databricks.com/aws/en/dev-tools/cli/authentication) · [OAuth U2M](https://docs.databricks.com/aws/en/dev-tools/auth/oauth-u2m).

## Remaining external validation

1. Configure CLI OAuth using the actual workspace URL and identify its SQL warehouse.
2. Inspect the real catalog/schema/table/volume lists and privileges; compare existing table schemas before any write.
3. Confirm the approved target schema and an existing writable volume. Do not assume `main.default` or create a volume implicitly.
4. Upload the local JSONL export to that verified volume, run the notebook's schema/data-quality checks and Delta `MERGE`, and query back the synthetic document/chunk/embedding counts.
5. Run Databricks-side retrieval and citation checks only after the cloud records are verified.
6. Provide the exact GitHub repository URL/owner before setting `origin`. Push remains disabled until explicit approval.
