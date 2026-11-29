from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from ingestion.pdf import ExtractedDocument
from processing.chunking import TextChunk


class LocalDocumentStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS documents (doc_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            conn.execute("CREATE TABLE IF NOT EXISTS chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, payload TEXT NOT NULL)")

    def upsert(self, document: ExtractedDocument, chunks: list[TextChunk]) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.execute("INSERT OR REPLACE INTO documents VALUES (?, ?)",
                         (document.doc_id, json.dumps(asdict(document), ensure_ascii=False)))
            for chunk in chunks:
                conn.execute("INSERT OR REPLACE INTO chunks VALUES (?, ?, ?)",
                             (chunk.chunk_id, chunk.doc_id, json.dumps(asdict(chunk), ensure_ascii=False)))

    def list_documents(self) -> list[dict]:
        with sqlite3.connect(self.path) as conn:
            rows = conn.execute("SELECT payload FROM documents ORDER BY rowid DESC").fetchall()
        return [json.loads(row[0]) for row in rows]

    def get_document(self, doc_id: str) -> dict | None:
        with sqlite3.connect(self.path) as conn:
            row = conn.execute("SELECT payload FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def all_chunks(self) -> list[TextChunk]:
        with sqlite3.connect(self.path) as conn:
            rows = conn.execute("SELECT payload FROM chunks ORDER BY doc_id, rowid").fetchall()
        return [TextChunk(**json.loads(row[0])) for row in rows]


def document_summary(document: dict) -> dict:
    return {key: document.get(key) for key in ("doc_id", "source_name", "source_path", "content_sha256", "category")}
