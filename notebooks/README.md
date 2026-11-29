# Databricks notebooks

Open `lakehouse_setup.py` from this folder in a Databricks Git folder. It performs read-only catalog/schema/table inspection by default. It never drops, truncates, or replaces an existing table. Any table creation step is an explicit, separately reviewed action in the reusable Databricks client.
