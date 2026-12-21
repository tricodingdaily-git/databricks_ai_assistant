from __future__ import annotations

import json
import hashlib
import sqlite3
from dataclasses import asdict
from pathlib import Path

from ingestion.pdf import ExtractedDocument, extract_pdf, normalize_source_path
from processing.chunking import TextChunk, chunk_document


class LocalDocumentStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS documents (doc_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            conn.execute("CREATE TABLE IF NOT EXISTS chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, payload TEXT NOT NULL)")
            conn.execute("""CREATE TABLE IF NOT EXISTS document_versions (
                version_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, content_sha256 TEXT NOT NULL,
                is_current INTEGER NOT NULL, payload TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS legacy_migrations (
                legacy_doc_id TEXT PRIMARY KEY, new_doc_id TEXT NOT NULL, version_id TEXT NOT NULL)""")

    def upsert(self, document: ExtractedDocument, chunks: list[TextChunk]) -> None:
        version_id = document.version_id or hashlib.sha256(
            f"{document.doc_id}:{document.content_sha256}".encode("utf-8")).hexdigest()
        if any(chunk.doc_id != document.doc_id or chunk.version_id not in {"", version_id} for chunk in chunks):
            raise ValueError("Chunks must reference the document and content version being stored")
        with sqlite3.connect(self.path) as conn:
            existing = conn.execute("SELECT payload FROM document_versions WHERE version_id=?", (version_id,)).fetchone()
            if existing:
                existing_payload = json.loads(existing[0])
                if not existing_payload.get("is_current", False):
                    previous = conn.execute(
                        "SELECT version_id, payload FROM document_versions WHERE doc_id=? AND is_current=1",
                        (document.doc_id,)).fetchall()
                    for prior_id, prior_payload in previous:
                        prior = json.loads(prior_payload)
                        prior["is_current"] = False
                        conn.execute("UPDATE document_versions SET is_current=0, payload=? WHERE version_id=?",
                                     (json.dumps(prior, ensure_ascii=False), prior_id))
                    existing_payload["is_current"] = True
                    payload_text = json.dumps(existing_payload, ensure_ascii=False)
                    conn.execute("UPDATE document_versions SET is_current=1, payload=? WHERE version_id=?",
                                 (payload_text, version_id))
                    conn.execute("INSERT OR REPLACE INTO documents VALUES (?, ?)",
                                 (document.doc_id, payload_text))
                # Existing chunks/embeddings are reused; no duplicate rows are inserted.
                return
            previous = conn.execute("SELECT version_id, payload FROM document_versions WHERE doc_id=? AND is_current=1",
                                     (document.doc_id,)).fetchall()
            for prior_id, prior_payload in previous:
                prior = json.loads(prior_payload)
                prior["is_current"] = False
                conn.execute("UPDATE document_versions SET is_current=0, payload=? WHERE version_id=?",
                             (json.dumps(prior, ensure_ascii=False), prior_id))
            payload = asdict(document) | {"version_id": version_id, "is_current": True}
            conn.execute("INSERT INTO document_versions VALUES (?, ?, ?, 1, ?)",
                         (version_id, document.doc_id, document.content_sha256,
                          json.dumps(payload, ensure_ascii=False)))
            conn.execute("INSERT OR REPLACE INTO documents VALUES (?, ?)",
                         (document.doc_id, json.dumps(payload, ensure_ascii=False)))
            for chunk in chunks:
                chunk_payload = asdict(chunk) | {"version_id": version_id}
                conn.execute("INSERT OR REPLACE INTO chunks VALUES (?, ?, ?)",
                             (chunk.chunk_id, chunk.doc_id, json.dumps(chunk_payload, ensure_ascii=False)))

    def list_documents(self, *, current_only: bool = True) -> list[dict]:
        with sqlite3.connect(self.path) as conn:
            if current_only:
                rows = conn.execute("SELECT payload FROM document_versions WHERE is_current=1 ORDER BY rowid DESC").fetchall()
                legacy = conn.execute("SELECT payload FROM documents WHERE doc_id NOT IN "
                                      "(SELECT DISTINCT doc_id FROM document_versions) AND doc_id NOT IN "
                                      "(SELECT legacy_doc_id FROM legacy_migrations) ORDER BY rowid DESC").fetchall()
                rows.extend(legacy)
            else:
                rows = conn.execute("SELECT payload FROM document_versions ORDER BY rowid DESC").fetchall()
                legacy = conn.execute("SELECT payload FROM documents WHERE doc_id NOT IN "
                                      "(SELECT DISTINCT doc_id FROM document_versions) ORDER BY rowid DESC").fetchall()
                rows.extend(legacy)
        return [json.loads(row[0]) for row in rows]

    def get_document(self, doc_id: str) -> dict | None:
        with sqlite3.connect(self.path) as conn:
            row = conn.execute("SELECT payload FROM document_versions WHERE doc_id=? AND is_current=1", (doc_id,)).fetchone()
            if row is None:
                row = conn.execute("SELECT payload FROM documents WHERE doc_id=? AND doc_id NOT IN "
                                   "(SELECT legacy_doc_id FROM legacy_migrations)", (doc_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def current_document_by_path(self, source_path: str) -> dict | None:
        with sqlite3.connect(self.path) as conn:
            rows = conn.execute("SELECT payload FROM document_versions WHERE is_current=1").fetchall()
        for (payload,) in rows:
            document = json.loads(payload)
            if document.get("source_path") == source_path:
                return document
        return None

    def migrate_legacy(self, source_root: str | Path, *, namespace: str = "default",
                       chunk_size: int = 1000, overlap: int = 150) -> int:
        """Adopt legacy rows whose original PDF remains under source_root."""
        root = Path(source_root).resolve()
        with sqlite3.connect(self.path) as conn:
            rows = conn.execute(
                "SELECT doc_id, payload FROM documents WHERE doc_id NOT IN "
                "(SELECT DISTINCT doc_id FROM document_versions) AND doc_id NOT IN "
                "(SELECT legacy_doc_id FROM legacy_migrations)").fetchall()
        migrated = 0
        for legacy_doc_id, payload in rows:
            old_document = json.loads(payload)
            raw_path = old_document.get("source_path")
            if not raw_path:
                continue
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = root / candidate
            if candidate.is_symlink() or not candidate.is_file():
                continue
            resolved = candidate.resolve()
            try:
                relative = resolved.relative_to(root)
            except ValueError:
                continue
            canonical = normalize_source_path(f"{namespace}/{relative.as_posix()}")
            document = extract_pdf(resolved, source_path=canonical, category=old_document.get("category"))
            if document.content_sha256 != old_document.get("content_sha256"):
                continue
            new_chunks = chunk_document(document, chunk_size=chunk_size, overlap=overlap)
            if not new_chunks:
                continue
            self.upsert(document, new_chunks)
            with sqlite3.connect(self.path) as conn:
                conn.execute("INSERT OR REPLACE INTO legacy_migrations VALUES (?, ?, ?)",
                             (legacy_doc_id, document.doc_id, document.version_id))
            migrated += 1
        return migrated

    def all_chunks(self, *, current_only: bool = True) -> list[TextChunk]:
        with sqlite3.connect(self.path) as conn:
            rows = conn.execute("SELECT payload FROM chunks ORDER BY doc_id, rowid").fetchall()
            current = {row[0] for row in conn.execute(
                "SELECT version_id FROM document_versions WHERE is_current=1").fetchall()}
            versioned_doc_ids = {row[0] for row in conn.execute(
                "SELECT DISTINCT doc_id FROM document_versions").fetchall()}
            migrated_legacy_ids = {row[0] for row in conn.execute(
                "SELECT legacy_doc_id FROM legacy_migrations").fetchall()}
        parsed = [TextChunk(**json.loads(row[0])) for row in rows]
        return [chunk for chunk in parsed if not current_only or chunk.version_id in current
                or (chunk.doc_id not in versioned_doc_ids and chunk.doc_id not in migrated_legacy_ids)]


def document_summary(document: dict) -> dict:
    """Public projection of a document; never includes extracted page text."""
    summary = {key: document.get(key) for key in (
        "doc_id", "version_id", "is_current", "source_name", "source_path", "content_sha256", "category")}
    page_texts = document.get("page_texts")
    summary["page_count"] = len(page_texts) if isinstance(page_texts, (list, tuple)) else document.get("page_count")
    return summary
