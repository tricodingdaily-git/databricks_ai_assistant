# Databricks setup checklist

The configured catalog and schema are `workspace.default`. Start with a read-only inspection:

```powershell
.\.venv\Scripts\python.exe -m scripts.inspect_databricks
```

Provide a workspace URL and SQL warehouse ID using environment variables or configure a Databricks CLI profile. The SDK consumes unified authentication; the project does not store tokens. Inspection lists current tables and describes each known project table if present. If auth, warehouse access, catalog access, or schema access fails, stop before attempting writes.

The write path is idempotent and table-specific: it creates a missing table and uses Delta `MERGE` keyed by stable IDs. Existing tables are never dropped/replaced. Review table schemas and privileges before enabling ingestion. Set a verified volume name for file transfer; do not pass a local Windows path as a Databricks path.

Free Edition offers serverless compute only and may restrict workspace features. Run the inspection against the actual workspace before relying on a volume, SQL warehouse, or Git folder workflow.
