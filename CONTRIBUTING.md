# Contributing

1. Create a feature branch from `main`.
2. Install the project with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
3. Keep credentials in environment variables or the Databricks unified-auth profile.
4. Add or update focused tests; mock external services and model downloads.
5. Run `.\.venv\Scripts\python.exe -m pytest -q` before opening a pull request.
6. Never add private PDFs, local model caches, tokens, or `.env` files to Git.
