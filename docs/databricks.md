# Databricks setup and safe execution

The project is isolated to catalog `tricodingdaily`, dedicated schema `lakehouse_ai`, and dedicated volume `landing`; its volume root is `/Volumes/tricodingdaily/lakehouse_ai/landing/`. This is the configured target, **not a claim that the schema or volume exists**. The integration never falls back to `workspace.default`, `tricodingdaily.default`, or `project1.default` and never creates a schema or volume automatically.

Configure `DATABRICKS_HOST` and `DATABRICKS_WAREHOUSE_ID` using environment variables or a secure Databricks CLI profile. Credentials are resolved through Databricks unified authentication; do not place tokens in project files. The environment defaults are shown in `.env.example`.

Start with a read-only inspection:

```powershell
.\.venv\Scripts\python.exe -m scripts.inspect_databricks
```

Inspection verifies the configured catalog, schema, volume, existing project table names, and required columns/types. Missing resources or access errors stop the run; no resource is created. Actual existence and grants must be checked in the intended workspace before proceeding.

## Optional upload

Local JSONL export is safe and requires no workspace access:

```powershell
.\.venv\Scripts\python.exe -m scripts.export_databricks --output data\generated\databricks-ingest.jsonl
```

An upload is a cloud write. It is disabled unless all three controls are supplied, and the JSONL is validated before contacting the Files API:

```powershell
.\.venv\Scripts\python.exe -m scripts.export_databricks `
  --output data\generated\databricks-ingest.jsonl `
  --upload --execute-writes --confirmation "WRITE tricodingdaily.lakehouse_ai"
```

## Optional Delta ingestion

`notebooks/lakehouse_setup.py` runs inspection-only by default, including when an input path is supplied. It validates JSONL fields/types, canonical hybrid IDs, document-version chunk completeness, non-null identity and text fields, 384-dimensional finite normalized embeddings, source key uniqueness, and every existing target schema before any DDL/DML. Since Delta `MERGE` uses `whenMatchedUpdateAll` and `whenNotMatchedInsertAll`, each target must have the exact expected column set and compatible types; extra data columns are rejected. Databricks `DESCRIBE TABLE` metadata rows prefixed with `#` are ignored, but no additional table metadata columns are supported. The embeddings target must be `ARRAY<FLOAT>`; input JSON decimal vectors may infer as `ARRAY<DOUBLE>` and are explicitly cast to float after validation. Integer embedding arrays and existing `ARRAY<DOUBLE>` target columns are rejected. Existing tables are never replaced or dropped. Table merge keys are `version_id` for Bronze/Silver, `chunk_id` for Chunks, `embedding_id` for Embeddings, and `doc_id` for Gold. Gold is merged last as the current-version pointer after detail-row and reference checks.

Only after reviewing the printed target and planned actions may an operator set `execute_writes=true` and enter the exact `WRITE tricodingdaily.lakehouse_ai` confirmation. If validation fails, execution stops before any table creation or merge. This project does not create catalogs, schemas, or volumes.

Free Edition behavior and permissions depend on the actual workspace configuration. A reachable SQL warehouse is needed for SDK Statement Execution; notebook Spark/Delta execution also depends on supported serverless compute and Unity Catalog permissions. These capabilities must be verified in the workspace. No cloud write is asserted or tested by local validation.
