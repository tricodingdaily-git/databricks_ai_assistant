from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from collections.abc import Iterable

from config.settings import settings
from embedding.local import EmbeddingCache, SentenceTransformerEmbedder
from ingestion.pdf import DocumentValidationError, extract_pdf
from ingestion.pdf import normalize_source_path
from processing.chunking import chunk_document
from retrieval.catalog import LocalDocumentStore
from retrieval.faiss_store import FaissVectorStore


def canonical_source_paths(relative_paths: Iterable[Path], namespace: str) -> list[str]:
    canonical = []
    seen = set()
    collisions = set()
    for path in relative_paths:
        identity = normalize_source_path(f"{namespace}/{path.as_posix()}")
        if identity in seen:
            collisions.add(identity)
        seen.add(identity)
        canonical.append(identity)
    if collisions:
        raise DocumentValidationError(f"Input paths collide after normalization: {sorted(collisions)}")
    return canonical


def resolve_source_namespace(input_dir: Path, configured_namespace: str | None = None) -> str:
    configured = configured_namespace or settings.source_namespace
    value = input_dir.name if configured.casefold() == "auto" else configured
    return normalize_source_path(value)


def ingest_directory(input_dir: Path, *, category: str | None = None,
                     source_namespace: str | None = None) -> dict[str, int]:
    pdfs = sorted(input_dir.rglob("*.pdf"))
    if not pdfs:
        return {"files_found": 0, "documents_ingested": 0, "documents_unchanged": 0,
                "legacy_documents_migrated": 0, "files_rejected": 0, "chunks_indexed": 0}
    namespace = resolve_source_namespace(input_dir, source_namespace)
    root = input_dir.resolve()
    relative_paths: list[Path] = []
    for path in pdfs:
        if path.is_symlink():
            raise DocumentValidationError(f"Symbolic-link PDFs are not supported: {path.name}")
        resolved = path.resolve(strict=True)
        try:
            relative = resolved.relative_to(root)
        except ValueError as exc:
            raise DocumentValidationError(f"PDF resolves outside the ingestion root: {path.name}") from exc
        relative_paths.append(relative)
    canonical_source_paths(relative_paths, namespace)
    store = LocalDocumentStore(settings.generated_dir / "documents.sqlite3")
    legacy_migrated = store.migrate_legacy(root, namespace=namespace,
                                           chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    accepted = rejected = 0
    unchanged = 0
    for path in pdfs:
        try:
            logical_path = normalize_source_path(f"{namespace}/{path.relative_to(input_dir).as_posix()}")
            content_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            previous = store.current_document_by_path(logical_path)
            if previous and previous.get("content_sha256") == content_sha256:
                unchanged += 1
                print(f"Unchanged source: {logical_path} (skipped)")
                continue
            document = extract_pdf(path, source_path=logical_path, category=category)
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
        index = FaissVectorStore(chunks, vectors, model_version=embedder.model_version)
        index.save(settings.vector_index_dir)
    return {"files_found": len(pdfs), "documents_ingested": accepted,
            "documents_unchanged": unchanged,
            "legacy_documents_migrated": legacy_migrated,
            "files_rejected": rejected, "chunks_indexed": len(chunks)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract, embed, and index PDFs locally")
    parser.add_argument("--input", type=Path, default=settings.data_dir / "sample_documents")
    parser.add_argument("--category", default=None)
    parser.add_argument("--namespace", default=settings.source_namespace,
                        help="Stable logical namespace for this source root (default: configured SOURCE_NAMESPACE)")
    args = parser.parse_args()
    if not args.input.is_dir():
        parser.error(f"Input directory does not exist: {args.input}")
    print(ingest_directory(args.input, category=args.category, source_namespace=args.namespace))


if __name__ == "__main__":
    main()
