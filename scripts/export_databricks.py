from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import asdict
from pathlib import Path

from config.settings import settings
from databricks.client import DatabricksClient
from embedding.local import EmbeddingCache, SentenceTransformerEmbedder
from retrieval.catalog import LocalDocumentStore


def export_jsonl(output: Path) -> int:
    documents = LocalDocumentStore(settings.generated_dir / "documents.sqlite3")
    chunks = documents.all_chunks()
    if not chunks:
        raise ValueError("No local chunks found. Run scripts/ingest.py first.")
    embedder = SentenceTransformerEmbedder(settings.model_name, settings.batch_size, settings.model_revision)
    vectors = EmbeddingCache(settings.embedding_cache).get_or_create(chunks, embedder)
    document_by_id = {item["doc_id"]: item for item in documents.list_documents()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for chunk, vector in zip(chunks, vectors, strict=True):
            doc = document_by_id[chunk.doc_id]
            row = {"doc_id": chunk.doc_id, "source_name": chunk.source_name,
                   "source_path": chunk.source_path, "content_sha256": doc["content_sha256"],
                   "category": chunk.category, "page_count": len(doc["page_texts"]),
                   "extracted_text": "\n\n".join(doc["page_texts"]),
                   "chunk_id": chunk.chunk_id, "chunk_index": chunk.chunk_index,
                   "page_number": chunk.page_number, "chunk_text": chunk.text,
                   "model_version": embedder.model_version, "dimension": len(vector),
                   "embedding": vector.tolist()}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export local chunk metadata/vectors; optionally upload to a verified UC volume")
    parser.add_argument("--output", type=Path, default=settings.generated_dir / "databricks-ingest.jsonl")
    parser.add_argument("--upload", action="store_true", help="Inspect target and upload into the configured existing volume")
    args = parser.parse_args()
    count = export_jsonl(args.output)
    print(f"Exported {count} chunks to {args.output}")
    if args.upload:
        client = DatabricksClient()
        inspection = client.inspect_target()
        print(f"Inspected {inspection['catalog']}.{inspection['schema']}: {len(inspection['tables'])} existing tables")
        target = client.upload_jsonl(str(args.output), relative_path=f"ingest-{uuid.uuid4().hex}.jsonl")
        print(f"Uploaded staged data to verified volume path: {target}")
        print("Next, run notebooks/lakehouse_setup.py in Databricks to validate and MERGE the staged rows.")


if __name__ == "__main__":
    main()
