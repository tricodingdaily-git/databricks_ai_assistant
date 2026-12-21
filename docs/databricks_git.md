# Databricks Git folders

1. Create a Git folder in the workspace and clone the repository after its GitHub remote is configured.
2. Keep Python modules under `src/` and notebooks under `notebooks/`.
3. Pull before notebook work. Avoid simultaneous edits to the same files in VS Code and Databricks.
4. The setup notebook locates `src/lakehouse_databricks` itself (from its own file path, the working directory, or `$LAKEHOUSE_REPO_ROOT`). The project package is deliberately not named `databricks`, so it cannot collide with the Databricks SDK/runtime package.
5. Do **not** run `%pip install -e .` in the notebook: that installs the full local stack (torch, FAISS, Streamlit, dev tools) onto serverless. The notebook needs only the Databricks runtime's PySpark/Delta plus the project's pure-Python validation/reporting modules. No extra notebook dependencies are required.
6. The notebook resolves `spark`/`dbutils` from the notebook globals, falling back to the active Spark session / `DBUtils`, and fails with a clear error outside Databricks.
7. Before any CREATE/MERGE, the notebook runs a read-only target-integrity preflight over existing tables (Delta format, null/empty/duplicate merge keys, orphan relationships). Dirty existing tables block all writes; missing tables are create-ok.
8. Commit and push from the Databricks Git UI only when the workspace copy is authoritative. The local project never pushes automatically.

Remaining on-workspace verification (not yet done): run the notebook in inspection mode on the actual serverless runtime with a synthetic versioned JSONL file to prove imports, `spark`/`dbutils`, `DeltaTable`, and the preflight queries against real Unity Catalog objects before any write approval.
