# Databricks notebooks

Open `lakehouse_setup.py` from this folder in a Databricks Git folder. It targets (widgets `catalog`/`schema`/`volume`, defaults shown) `tricodingdaily.lakehouse_ai` and `/Volumes/tricodingdaily/lakehouse_ai/landing/`, but verifies these resources before use and never creates a schema or volume. It is inspection-only by default. Table creation and Delta merges require `execute_writes=true` plus the exact `WRITE tricodingdaily.lakehouse_ai` confirmation, after all input and existing table schema checks pass. Existing tables are never dropped, replaced, or overwritten.
