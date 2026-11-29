# Databricks Git folders

1. Create a Git folder in the workspace and clone the repository after its GitHub remote is configured.
2. Keep Python modules under `src/` and notebooks under `notebooks/`.
3. Pull before notebook work. Avoid simultaneous edits to the same files in VS Code and Databricks.
4. The setup notebook adds `src/` to `sys.path`; from a notebook attached to the repository root, `%pip install -e .` also makes project modules available.
5. Commit and push from the Databricks Git UI only when the workspace copy is authoritative. The local project never pushes automatically.
