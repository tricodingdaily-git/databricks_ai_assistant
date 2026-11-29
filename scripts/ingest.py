from __future__ import annotations

import argparse
from pathlib import Path

from config.settings import settings
from embedding.local import EmbeddingCache, SentenceTransformerEmbedder
from ingestion.pdf import DocumentValidationError, extract_pdf
from processing.chunking import chunk_document
from retrieval.catalog import LocalDocumentStore
from retrieval.faiss_store import FaissVectorStore


def ingest_directory(input_dir: Path, *, category: str | None = None) -> dict[str, int]:
    pdfs = sorted(input_dir.rglob("*.pdf"))
    if not pdfs:
        return {"files_found": 0, "documents_ingested": 0, "files_rejected": 0, "chunks_indexed": 0}
    store = LocalDocumentStore(settings.generated_dir / "documents.sqlite3")
    accepted = rejected = 0
    for path in pdfs:
        try:
            document = extract_pdf(path, category=category)
            chunks = chunk_document(document, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
            if not chunks:
                raise DocumentValidationError("No chunks were produced")
            store.upsert(document, chunks)
            accepted += 1
            print(f"Indexed source: {path.name} ({len(chunks)} chunks)")
        except DocumentValidationError as exc:
            rejected += 1
            print(f"Skipped {path.name}: {exc}")
    chunks = store.all_chunks()
    if chunks:
        embedder = SentenceTransformerEmbedder(settings.model_name, settings.batch_size, settings.model_revision)
        vectors = EmbeddingCache(settings.embedding_cache).get_or_create(chunks, embedder)
        index = FaissVectorStore(chunks, vectors)
        index.save(settings.vector_index_dir)
    return {"files_found": len(pdfs), "documents_ingested": accepted,
            "files_rejected": rejected, "chunks_indexed": len(chunks)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract, embed, and index PDFs locally")
    parser.add_argument("--input", type=Path, default=settings.data_dir / "sample_documents")
    parser.add_argument("--category", default=None)
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error(f"Input directory does not exist: {args.input}")
    print(ingest_directory(args.input, category=args.category))


if __name__ == "__main__":
    main()
