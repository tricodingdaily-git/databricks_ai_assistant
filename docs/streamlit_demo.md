# Streamlit demo shapes

Public demo is live at tricodingdaily-lakehouse-ai.streamlit.app.

## Public demo (Streamlit Community Cloud) — live

Entrypoint: `demo/app.py` with `demo/requirements.txt` beside it (Community
Cloud installs the requirements file next to the main file). It sets
`LAKEHOUSE_DEMO_MODE=public`.

- **Synthetic documents + capped session upload.** Three fictional
  Acme Widgets PDFs (HR policy, IT runbook, finance SOP) are generated
  at startup from `src/demo/synthetic.py`; no binary PDFs are committed.
  Visitors may upload ONE PDF (max 5 MB, 20 pages, ~60k chars/100
  chunks, 5 uploads/session/hour): parsed from memory, session-only,
  never written to disk/shared index, removable in the UI, with a
  do-not-upload-private/client-data warning. Search scope toggles
  synthetic+upload / upload-only / synthetic-only. Regenerate synthetic
  PDFs locally with `python scripts/generate_demo_pdfs.py`.
- **No LLM key, no per-question spend.** Answers are extractive: verbatim
  sentences from the retrieved synthetic excerpts with `[n]` citations.
  The relevance gate runs first, so unrelated questions return the
  no-evidence message instead of an invented answer.
- **Embeddings:** local `all-MiniLM-L6-v2` on CPU (downloaded on cold
  start), in-memory numpy cosine + lexical retrieval over the demo chunks.
  No FAISS, FastAPI, OpenAI, PySpark or Databricks packages in
  `demo/requirements.txt`.
- **Abuse caps:** 20 questions/searches and 5 uploads per session per
  hour, 500-char questions, top-k capped at 5, sample-question buttons,
  warning banner, contact CTA via `DEMO_CONTACT_URL` (defaults to repo).
- **Ephemeral by design:** index and chat history vanish on restart; the
  synthetic index rebuilds at startup. Never enter private/client data.
- `DEMO_EMBEDDER=hashing` swaps in a deterministic bag-of-words embedder
  for CI/headless smoke only; do not set it on the public deployment.

### Deploy steps (user, after approval)

1. Go to https://share.streamlit.io and sign in with GitHub
   (`tricodingdaily-git`); authorize Streamlit for the
   `databricks_ai_assistant` repository if prompted.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `tricodingdaily-git/databricks_ai_assistant`;
   Branch: `main` (after the demo PR is merged);
   Main file path: `demo/app.py`.
4. App URL: choose a subdomain, e.g. `lakehouse-ai-demo`.
5. Advanced settings: Python 3.12. Secrets: none required. Optionally set
   `DEMO_CONTACT_URL` to a LinkedIn/Upwork/Fiverr profile URL once live.
   Do **not** add `OPENAI_API_KEY`, Databricks tokens or any client secret.
6. Click **Deploy**. First build installs CPU torch + MiniLM and can take
   several minutes; the app sleeps when idle and wakes on visit.
7. Verify: banner visible, sample question answers with citations,
   unrelated question (e.g. cooking) returns no-evidence, Documents tab
   lists the 3 synthetic PDFs, mobile layout readable.
8. Share the public URL for the portfolio/freelance profiles.

### Remaining verification at deploy time

1. Cold-start time and memory with CPU torch + MiniLM on the free tier.
2. Sleep/wake behaviour and public-URL abuse in practice.
3. Screenshots for portfolio/gigs from the live URL.

## HTTP mode (local / private demo)

- Run FastAPI separately, then `streamlit run app/streamlit_app.py`.
- UI dependencies only: `app/requirements.txt` (streamlit + requests).
- Set `API_URL` and `API_KEY`; the UI sends `X-API-Key` to the API.
- This is the private/client-demo shape: API auth, rate limits and cost
  caps apply, and document storage stays on the API host. Client
  documents stay in the client's environment; no retained client files
  without explicit consent.

## In-process mode (legacy single-process shape)

- `LAKEHOUSE_DEMO_MODE=inprocess` embeds the full service layer
  (SQLite catalog + FAISS) in the Streamlit process. Superseded for the
  public demo by `public` mode above; kept for local experimentation.
  Storage is ephemeral and chat needs a configured LLM key there.
