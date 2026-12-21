# Streamlit demo shapes

Two supported shapes; nothing here is deployed yet.

## HTTP mode (local / private demo)

- Run FastAPI separately, then `streamlit run app/streamlit_app.py`.
- UI dependencies only: `app/requirements.txt` (streamlit + requests).
- Set `API_URL` and `API_KEY`; the UI sends `X-API-Key` to the API.
- This is the private/client-demo shape: API auth, rate limits and cost
  caps apply, and document storage stays on the API host.

## In-process mode (single-process public demo)

- Set `LAKEHOUSE_DEMO_MODE=inprocess` and install `requirements-demo.txt`
  (no pyspark, databricks-sdk, uvicorn or dev tools).
- The service layer runs inside the Streamlit process, which is the only
  shape Streamlit Community Cloud can host (one process, no sidecar API).
- **Ephemeral storage:** SQLite catalog, FAISS index and model cache are
  lost on restart. Ship a pre-baked synthetic index or rebuild from
  synthetic documents at startup; the UI shows an ephemeral-storage warning.
- **Synthetic documents only.** No uploads of private/client files, no
  retained client data. Chat either needs a capped `OPENAI_API_KEY` in
  platform secrets or runs search-only; decide before publishing.
- Secrets come from the platform secret store / environment, never `.env`
  files committed to Git.

## Remaining verification before any public deployment

1. Cold-start time and memory with CPU torch + MiniLM on the free tier.
2. Pre-baked index packaging and startup rebuild path.
3. Platform secret wiring (`API_KEY` not needed in-process; `OPENAI_API_KEY`
   only if capped chat is funded).
4. Abuse controls for a public URL (the in-process demo bypasses API rate
   limits, so keep chat disabled or tightly capped).
