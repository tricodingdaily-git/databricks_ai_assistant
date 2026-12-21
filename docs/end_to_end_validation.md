# End-to-end validation report

**Run date:** 2026-12-01
**Project path:** `C:\freelance_project\ai_agent`
**Python:** 3.12.10, 64-bit
**Git branch:** `main`

No Databricks workspace hostname or personal account identifiers are recorded in this report.

## Current local verification (2026-12-19)

- Python: 3.12.10, 64-bit.
- Full suite: **118 passed** in 27.37 seconds using `-p no:cacheprovider`.
- `pip check`: **No broken requirements found.**
- `git diff --check`: **passed**; Git printed line-ending conversion warnings only.
- Ruff: **not run**; Ruff is not installed in the project environment.
- Databricks CLI: **not run**; Windows returned `Access is denied` when invoking the executable. Current authentication and workspace metadata are therefore **UNKNOWN**. The previously reported 2026-12-01 metadata inspection is historical and was not repeated.
- No Databricks SQL, upload, notebook, or cloud mutation was run. No cloud resources were changed.
- Initial working tree on 2026-12-19: 21 modified tracked files plus 2 untracked files. After local corrections and documentation updates: 26 modified tracked files plus 2 untracked files; no commit or push was made.
## Historical read-only cloud and GitHub validation (2026-12-01)

### Databricks authentication and workspace discovery

- Databricks CLI **1.28.0** is installed. OAuth authentication succeeded, and the current-user check succeeded. Personal identity fields are intentionally omitted.
- Discovered catalogs: `workspace`, `system`, `samples`, `project1`.
- Discovered schemas: `workspace.default`, `workspace.information_schema`, `project1.default`, `project1.information_schema`.
- Existing volume: `project1.default.ai_documents`. Its read-only listing showed four PDFs. This is pre-existing workspace content; its relationship to or ownership by this project has not been established. No file contents are described here.
- Warehouse: **Serverless Starter Warehouse**, size **2X-Small**, state **STOPPED**. It was not started.
- These checks verified metadata visibility only. Table write privileges, volume write privileges, and the schemas of the project's target tables have not been tested.
- No catalogs, schemas, volumes, tables, files, warehouses, or other workspace objects were created, modified, started, uploaded, or deleted.

### Historical result (2026-11-30)

The earlier check ran in a shell where the CLI and OAuth profile were unavailable; the SDK could not authenticate, and an anonymous current-user request returned HTTP 401. That historical result is superseded by the authenticated read-only checks above.

### Local repository and GitHub readiness

- Local branch is `main`; local phase/feature commits are present.
- Remote `origin` is configured. The GitHub repository was verified empty. `git fetch origin` completed successfully. No push, pull, reset, rebase, or history rewrite was performed.
- `.gitignore` covers `.env`, private PDFs, generated database/index/vector files, model directories, local runtimes, and generated data/logs. The credential scan found no token-shaped values or populated secret assignments. `.env.example` is the only tracked environment template; no actual `.env` is present.
- The local synthetic PDF and generated SQLite/FAISS artifacts are ignored. No private PDF, database, vector index, model-weight, or log file is tracked.

### Static Databricks compatibility review

- Installed local package versions: Databricks SDK **0.171.0**, PySpark **3.5.10**, Sentence Transformers **6.3.0**, FAISS CPU **1.16.0**, CPU PyTorch **2.15.0+cpu**. PySpark imported successfully under Python **3.12.10**. Apache Spark 3.5 installation documentation lists Python 3.8 and above as supported; that establishes local package compatibility, not Databricks workspace compatibility. [PySpark 3.5 installation](https://spark.apache.org/docs/3.5.9/api/python/getting_started/install.html)
- Project dependencies are declared in `pyproject.toml` and installed through `requirements.txt`. The cloud path needs `databricks-sdk`, and its notebook needs Databricks-provided PySpark and Delta APIs (`delta.tables.DeltaTable`). The local package does not include `delta-spark` or establish a local Delta runtime; Delta operations in this design run in the Databricks notebook/runtime.
- The SDK path uses SQL Statement Execution for read-only `SHOW TABLES` / `SHOW VOLUMES` inspection and only creates missing Delta tables after inspection/schema checks. The notebook validates staged rows and merges records into the five Delta tables. No `DROP`, `CREATE OR REPLACE`, or `TRUNCATE` operation is present in the reviewed path. These write calls have **not** been cloud-tested.
- SQL Statement Execution requires a reachable SQL warehouse and workspace permissions. For Unity Catalog table writes, expect catalog/schema usage permissions, `CREATE TABLE` for missing tables, and table-level read/modify access for merges. Exact grants were not checked.
- Volume listing and transfer require a Unity Catalog-enabled workspace, `USE CATALOG`, `USE SCHEMA`, and volume privileges. Reads need `READ VOLUME`; adding/updating files needs `READ VOLUME` and `WRITE VOLUME`. The SDK upload path first verifies a named existing volume and targets `/Volumes/<catalog>/<schema>/<volume>/...`; it does not create a volume. [Volume privileges](https://docs.databricks.com/aws/en/volumes/privileges) · [Volume path/runtime requirements](https://docs.databricks.com/aws/en/volumes)
- Free Edition currently provides serverless-only compute and one SQL warehouse limited to 2X-Small, subject to quotas. This design uses the SQL warehouse for the SDK Statement Execution API, serverless Spark for notebook `MERGE`, and local FAISS for retrieval; it does not require Databricks AI Search direct vector access. The authenticated workspace identity and warehouse metadata were verified read-only; compute execution, permissions, and compatibility of actual cloud writes remain unverified. [Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations)

## Status summary

The local application results below are historical checks from 2026-11-30. The cloud and GitHub rows reflect the latest read-only PowerShell checks from 2026-12-01.

| Area | Status | Evidence / limit |
|---|---|---|
| Local API and UI startup | Historical local test | FastAPI `/health` and Streamlit `/_stcore/health` both returned HTTP 200 on 2026-11-30. |
| PDF ingestion, extraction, chunking | Historical local test | One synthetic PDF extracted (1 page, 299 characters) and produced 1 chunk. |
| Invalid document handling | Historical local test | Wrong extension, invalid PDF header, and missing EOF marker were rejected; the EOF precheck fixed a parser stall. |
| Embedding generation | Historical local test | CPU `all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, shape `(1, 384)`, norm `1.000000`. |
| FAISS semantic retrieval | Historical local test | Real model and local FAISS index returned the synthetic source; observed cosine score `0.5170`. |
| Keyword and hybrid retrieval | Historical local test | Keyword score `0.6667`; API `/search` returned the synthetic source with RRF score `0.016393` (a ranking score, not cosine similarity). |
| RAG context and citations | Historical local test with deterministic provider | Real local retrieval plus fake provider returned citation `[1]` and its source reference. |
| No-result behavior | Historical local test | `/chat` returned a safe no-evidence response and no references for a non-matching category. |
| Real LLM provider | Unverified | Prior local check had no `OPENAI_API_KEY`; no external LLM call was made. |
| PDF upload UI/API | Not implemented / unverified | No upload route or Streamlit file picker; CLI ingestion was tested instead. |
| Databricks CLI authentication | Cloud-tested, read-only | CLI 1.28.0; OAuth authentication and current-user check succeeded. Identity fields omitted. |
| Databricks catalog/schema discovery | Cloud-tested, read-only | Catalogs and schemas are listed in the current validation section above. |
| Databricks volume and warehouse discovery | Cloud-tested, read-only | Existing volume and file count are listed above; Serverless Starter Warehouse is 2X-Small and STOPPED. |
| Databricks table/volume write permissions | Unverified | Metadata discovery succeeded; table write grants and volume write grants were not tested. |
| Local-to-cloud transfer and Delta records | Unverified | No upload or Delta table write/read test was performed. |
| Databricks semantic retrieval / cloud-grounded answers | Unverified | Cloud records and retrieval have not been tested; semantic retrieval remains locally tested with FAISS. |
| GitHub remote | Read-only verified | `origin` is configured and the remote repository is empty. No push has been performed. |

## Historical local procedure and results (2026-11-30)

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

## Historical Git and artifact review (2026-11-30)

- At that historical point, `main` was clean before the PDF validation fix and no remote was set.
- The workspace scan found no token-shaped strings or populated secret environment assignments. The tracked `.env.example` contains variable placeholders only.
- No PDFs, model weights, FAISS index, NumPy arrays, or SQLite databases are tracked. The generated SQLite/FAISS artifacts under `data/generated/` and the synthetic PDF are ignored by Git. Hugging Face cached model weights live outside this repository in the user's profile cache.
- Historical result (2026-11-30): no remote was configured at that time. This was superseded by the current read-only verification above; nothing has been pushed.

## Static Databricks compatibility review

The local package review remains static and is separate from cloud-write validation. Installed local versions were Databricks SDK **0.171.0**, PySpark **3.5.10**, Sentence Transformers **6.3.0**, FAISS CPU **1.16.0**, and CPU PyTorch **2.15.0+cpu**. PySpark imported under Python **3.12.10**; Apache Spark 3.5 documentation lists Python 3.8 and above as supported. [PySpark 3.5 installation](https://spark.apache.org/docs/3.5.9/api/python/getting_started/install.html)

The application uses SQL Statement Execution for catalog SQL and requires a SQL warehouse for those calls. The notebook uses Databricks-provided PySpark and Delta APIs (`delta.tables.DeltaTable`); the local environment does not provide a local Delta runtime. The project uses local FAISS and does not require Databricks AI Search direct vector access.

Free Edition has serverless-only compute and one SQL warehouse up to 2X-Small, subject to quotas. The discovered Serverless Starter Warehouse is 2X-Small but STOPPED. No warehouse was started. This is a static compatibility assessment, not a cloud write test. [Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations) · [Unity Catalog requirements](https://docs.databricks.com/aws/en/data-governance/unity-catalog/requirements) · [Volumes](https://docs.databricks.com/aws/en/volumes)

## Remaining external validation

1. **Completed:** authenticated read-only current-user check and catalog/schema discovery.
2. **Completed:** read-only discovery of `project1.default.ai_documents` and its four PDFs; this volume is pre-existing and is not identified as project-owned.
3. **Completed:** read-only discovery of the STOPPED Serverless Starter Warehouse; do not start it as part of this report update.
4. **Remaining:** inspect existing project table names/schemas and the actual table/volume grants before selecting any write target. Do not infer that the existing volume or any schema belongs to this project.
5. **Remaining:** after an approved schema/volume and warehouse are available, perform a separately authorized synthetic transfer, Delta `MERGE`, read-back, and cloud retrieval test. No cloud write has been tested.
6. **GitHub:** `origin` is configured and the repository is verified empty. No push has been performed; wait for explicit approval before pushing.
