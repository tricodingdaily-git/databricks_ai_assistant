from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from config.settings import settings
from lakehouse_databricks.client import DatabricksClient
from embedding.local import EmbeddingCache, SentenceTransformerEmbedder
from ingestion.pdf import normalize_source_path
from retrieval.catalog import LocalDocumentStore


def export_jsonl(output: Path) -> int:
    documents = LocalDocumentStore(settings.generated_dir / "documents.sqlite3")
    chunks = documents.all_chunks()
    if not chunks:
        raise ValueError("No local chunks found. Run scripts/ingest.py first.")
    document_by_id = {item["doc_id"]: item for item in documents.list_documents()}
    legacy_or_noncanonical = []
    for chunk in chunks:
        try:
            canonical_path = normalize_source_path(chunk.source_path)
        except ValueError:
            canonical_path = None
        doc = document_by_id.get(chunk.doc_id, {})
        if (not chunk.version_id or chunk.source_path != canonical_path
                or doc.get("version_id") != chunk.version_id):
            legacy_or_noncanonical.append(chunk)
    if legacy_or_noncanonical:
        raise ValueError(
            f"Cannot export {len(legacy_or_noncanonical)} legacy/noncanonical chunks; "
            "re-ingest their PDFs from the configured root first")
    embedder = SentenceTransformerEmbedder(settings.model_name, settings.batch_size, settings.model_revision)
    vectors = EmbeddingCache(settings.embedding_cache).get_or_create(chunks, embedder)
    chunk_counts = Counter((chunk.doc_id, chunk.version_id) for chunk in chunks)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for chunk, vector in zip(chunks, vectors, strict=True):
            doc = document_by_id[chunk.doc_id]
            row = {"doc_id": chunk.doc_id, "source_name": chunk.source_name,
                   "source_path": chunk.source_path, "content_sha256": doc["content_sha256"],
                   "category": chunk.category, "page_count": len(doc["page_texts"]),
                   "document_chunk_count": chunk_counts[(chunk.doc_id, chunk.version_id)],
                   "extracted_text": "\n\n".join(doc["page_texts"]),
                   "chunk_id": chunk.chunk_id, "chunk_index": chunk.chunk_index,
                   "page_number": chunk.page_number, "chunk_text": chunk.text,
                   "model_version": embedder.model_version, "dimension": len(vector),
                   "embedding_id": hashlib.sha256(
                       f"{chunk.chunk_id}:{embedder.model_version}".encode("utf-8")).hexdigest(),
                   "embedding": vector.tolist()}
            version_id = chunk.version_id or doc.get("version_id")
            if not version_id:
                raise ValueError(f"Missing version identity for chunk {chunk.chunk_id}")
            row["version_id"] = version_id
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export local chunk metadata/vectors; optionally upload to a verified UC volume")
    parser.add_argument("--output", type=Path, default=settings.generated_dir / "databricks-ingest.jsonl")
    parser.add_argument("--upload", action="store_true", help="Request upload (requires explicit write mode and confirmation)")
    parser.add_argument("--execute-writes", action="store_true", help="Enable the explicitly requested volume upload")
    parser.add_argument("--confirmation", default="", help="Must exactly equal: WRITE tricodingdaily.lakehouse_ai")
    args = parser.parse_args()
    count = export_jsonl(args.output)
    print(f"Exported {count} chunks to {args.output}")
    if args.upload and not args.execute_writes:
        raise SystemExit("Upload requires --execute-writes and --confirmation 'WRITE tricodingdaily.lakehouse_ai'")
    if args.execute_writes and not args.upload:
        raise SystemExit("--execute-writes is only valid together with --upload")
    if args.upload:
        if args.confirmation != "WRITE tricodingdaily.lakehouse_ai":
            raise SystemExit("Confirmation mismatch; expected exactly: WRITE tricodingdaily.lakehouse_ai")
        client = DatabricksClient()
        inspection = client.inspect_target()
        print(f"Target: {inspection['catalog']}.{inspection['schema']}.{inspection['volume']}")
        print(f"Planned action: upload validated JSONL to {inspection['volume_path']}/ingest-<uuid>.jsonl")
        target = client.upload_jsonl(
            str(args.output), relative_path=f"ingest-{uuid.uuid4().hex}.jsonl",
            write_enabled=True, confirmation=args.confirmation)
        print(f"Uploaded staged data to verified volume path: {target}")
        print("Next, run notebooks/lakehouse_setup.py in inspection mode to review the staged rows; Delta writes require separate explicit confirmation.")


if __name__ == "__main__":
    main()
