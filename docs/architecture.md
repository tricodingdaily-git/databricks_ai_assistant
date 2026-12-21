# Architecture and data flow

1. PDF ingestion validates file type, size, and extracted text; SHA-256 identifies file revisions.
2. Chunking adds stable IDs and keeps document/category/source metadata.
3. The local CPU embedding model creates normalized 384-value vectors; a SQLite cache keyed by chunk content and model revision avoids repeat work.
4. FAISS stores local vectors for semantic search. Keyword search runs over chunk text; hybrid search fuses rankings.
5. The RAG layer gives retrieved chunks and source labels to an optional LLM and requires citations to the supplied references.
6. FastAPI exposes search, chat, and document routes; Streamlit calls the API.
7. Databricks integration targets the isolated resources `tricodingdaily.lakehouse_ai` and `/Volumes/tricodingdaily/lakehouse_ai/landing/`, with tables `ai_docs_bronze`, `ai_docs_silver`, `ai_docs_chunks`, `ai_docs_embeddings`, and `ai_docs_gold`. These names are configuration targets; the project does not assume they exist.
8. Databricks inspection is read-only by default. It verifies catalog, schema, volume, and existing table schemas without creating missing resources. JSONL is validated for required fields, types, unique merge keys, and finite normalized 384-dimensional embeddings before any write path.
9. Upload and Delta DDL/DML require explicit write enablement and the exact confirmation `WRITE tricodingdaily.lakehouse_ai`. Existing tables are never overwritten or dropped. Bronze and Silver merge on `version_id`, Chunks on `chunk_id`, Embeddings on `embedding_id`, and Gold on `doc_id`. Gold is the current-version pointer; historical detail rows are retained.

All local artifacts are under `data/generated/`. They are reproducible and Git-ignored. Credentials are read from the environment or Databricks unified authentication.
