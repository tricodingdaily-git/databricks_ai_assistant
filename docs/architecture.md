# Architecture and data flow

1. PDF ingestion validates file type, size, and extracted text; SHA-256 identifies file revisions.
2. Chunking adds stable IDs and keeps document/category/source metadata.
3. The local CPU embedding model creates normalized 384-value vectors; a SQLite cache keyed by chunk content and model revision avoids repeat work.
4. FAISS stores local vectors for semantic search. Keyword search runs over chunk text; hybrid search fuses rankings.
5. The RAG layer gives retrieved chunks and source labels to an optional LLM and requires citations to the supplied references.
6. FastAPI exposes search, chat, and document routes; Streamlit calls the API.
7. Databricks integration uses the SDK Statement Execution API for SQL and the Files API for explicit volume uploads. Existing target tables are inspected before any create/merge operation.

All local artifacts are under `data/generated/`. They are reproducible and Git-ignored. Credentials are read from the environment or Databricks unified authentication.
