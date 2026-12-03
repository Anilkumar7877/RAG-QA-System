import os
import sqlite3
from typing import List, Dict, Any, Optional

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")


def get_chunks_db_path() -> str:
    """Return path to SQLite database storing document chunk states."""
    os.makedirs(CHROMA_PATH, exist_ok=True)
    return os.path.join(CHROMA_PATH, "chunks_store.sqlite3")


def init_chunk_store():
    """Ensure database table exists for storing chunk records and status."""
    db_path = get_chunks_db_path()
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                session_id TEXT,
                chunk_index INTEGER,
                chunk_id TEXT,
                chunk_hash TEXT,
                page INTEGER,
                source TEXT,
                content TEXT,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (session_id, chunk_index)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_session_status 
            ON document_chunks(session_id, status)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_hash 
            ON document_chunks(chunk_hash)
        """)


def save_chunks_for_session(session_id: str, chunks_data: List[Dict[str, Any]]):
    """Save parsed chunks with initial status ('pending' or 'done' if already cached)."""
    init_chunk_store()
    db_path = get_chunks_db_path()
    with sqlite3.connect(db_path) as conn:
        # Check if chunks already exist for this session
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM document_chunks WHERE session_id = ?", (session_id,))
        existing_count = cursor.fetchone()[0]

        if existing_count > 0:
            # If already exists, do not overwrite to keep existing 'done' states for resume
            return

        conn.executemany("""
            INSERT OR IGNORE INTO document_chunks (
                session_id, chunk_index, chunk_id, chunk_hash, page, source, content, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            (
                session_id,
                c["chunk_index"],
                c["chunk_id"],
                c["chunk_hash"],
                c.get("page", 1),
                c.get("source", "document.pdf"),
                c["content"],
                c.get("status", "pending")
            )
            for c in chunks_data
        ])


def get_pending_chunks(session_id: str, limit: int = 80) -> List[Dict[str, Any]]:
    """Retrieve up to `limit` pending chunks for the given session."""
    init_chunk_store()
    db_path = get_chunks_db_path()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("""
            SELECT session_id, chunk_index, chunk_id, chunk_hash, page, source, content, status
            FROM document_chunks
            WHERE session_id = ? AND status = 'pending'
            ORDER BY chunk_index ASC
            LIMIT ?
        """, (session_id, limit))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def mark_chunks_done(session_id: str, chunk_identifiers: List[Any]):
    """Update status of processed chunk indices or chunk IDs to 'done'."""
    if not chunk_identifiers:
        return
    init_chunk_store()
    db_path = get_chunks_db_path()
    with sqlite3.connect(db_path) as conn:
        placeholders = ",".join("?" for _ in chunk_identifiers)
        first_item = chunk_identifiers[0]
        column = "chunk_index" if isinstance(first_item, int) else "chunk_id"
        conn.execute(
            f"UPDATE document_chunks SET status = 'done' WHERE session_id = ? AND {column} IN ({placeholders})",
            [session_id] + list(chunk_identifiers)
        )


def get_session_chunk_progress(session_id: str) -> Dict[str, Any]:
    """Return completed, pending, and total chunk counts for the session."""
    init_chunk_store()
    db_path = get_chunks_db_path()
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) as done_count,
                SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) as pending_count
            FROM document_chunks
            WHERE session_id = ?
        """, (session_id,))
        row = cursor.fetchone()
        total = row[0] or 0
        done_count = row[1] or 0
        pending_count = row[2] or 0

        return {
            "session_id": session_id,
            "total": total,
            "completed": done_count,
            "pending": pending_count,
            "is_done": (total > 0 and pending_count == 0)
        }
