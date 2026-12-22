import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "workspace.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                error TEXT,
                citations_json TEXT,
                trace_json TEXT,
                model_used TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT,
                doc_type TEXT NOT NULL,
                page_count INTEGER DEFAULT 0,
                chunk_count INTEGER DEFAULT 0,
                table_count INTEGER DEFAULT 0,
                ocr_pages_json TEXT,
                stored_path TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
            CREATE INDEX IF NOT EXISTS idx_documents_chat ON documents(chat_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(chat_id, file_hash);
            """
        )


def ensure_chat(chat_id: str, title: str = "New chat") -> None:
    now = _utc_now()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO chats (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (chat_id, title, now, now),
        )


def create_chat(chat_id: str, title: str = "New chat") -> dict[str, Any]:
    now = _utc_now()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO chats (id, title, created_at, updated_at)
            VALUES (?, ?, COALESCE((SELECT created_at FROM chats WHERE id = ?), ?), ?)
            """,
            (chat_id, title, chat_id, now, now),
        )
    return {"id": chat_id, "title": title, "created_at": now, "updated_at": now}


def rename_chat(chat_id: str, title: str) -> None:
    now = _utc_now()
    with get_conn() as conn:
        conn.execute(
            "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
            (title.strip() or "New chat", now, chat_id),
        )


def list_chats() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.title, c.created_at, c.updated_at,
                   (SELECT COUNT(*) FROM documents d WHERE d.chat_id = c.id) AS doc_count
            FROM chats c
            ORDER BY c.updated_at DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def delete_chat(chat_id: str) -> list[str]:
    """Delete a chat and return stored_paths of any uploaded PDFs to clean up."""
    with get_conn() as conn:
        doc_rows = conn.execute(
            "SELECT stored_path FROM documents WHERE chat_id = ? AND stored_path IS NOT NULL",
            (chat_id,),
        ).fetchall()
        paths = [r["stored_path"] for r in doc_rows if r["stored_path"]]
        conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
    return paths


def add_message(
    chat_id: str,
    role: str,
    content: str,
    error: str | None = None,
    citations: list[dict[str, Any]] | None = None,
    trace: dict[str, Any] | None = None,
    model_used: str | None = None,
) -> int:
    ensure_chat(chat_id)
    now = _utc_now()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO messages
                (chat_id, role, content, error, citations_json, trace_json, model_used, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chat_id,
                role,
                content,
                error,
                json.dumps(citations) if citations else None,
                json.dumps(trace) if trace else None,
                model_used,
                now,
            ),
        )
        conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
        return int(cur.lastrowid)


def get_messages(chat_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE chat_id = ? ORDER BY id ASC",
            (chat_id,),
        ).fetchall()
    messages = []
    for r in rows:
        messages.append(
            {
                "id": r["id"],
                "role": r["role"],
                "text": r["content"],
                "error": r["error"],
                "citations": json.loads(r["citations_json"]) if r["citations_json"] else [],
                "trace": json.loads(r["trace_json"]) if r["trace_json"] else None,
                "model_used": r["model_used"],
                "created_at": r["created_at"],
            }
        )
    return messages


def get_recent_history(chat_id: str, limit: int = 8) -> list[dict[str, str]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT role, content FROM messages
            WHERE chat_id = ? AND content != '' AND error IS NULL
            ORDER BY id DESC LIMIT ?
            """,
            (chat_id, limit),
        ).fetchall()
    return [{"role": r["role"], "text": r["content"]} for r in reversed(rows)]


def get_document_by_hash(chat_id: str, file_hash: str) -> dict[str, Any] | None:
    if not file_hash:
        return None
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE chat_id = ? AND file_hash = ? LIMIT 1",
            (chat_id, file_hash),
        ).fetchone()
    if not row:
        return None
    item = dict(row)
    item["ocr_pages"] = json.loads(item.pop("ocr_pages_json") or "[]")
    return item


def register_document(
    doc_id: str,
    chat_id: str,
    filename: str,
    doc_type: str,
    page_count: int,
    chunk_count: int,
    table_count: int = 0,
    ocr_pages: list[int] | None = None,
    file_hash: str | None = None,
    stored_path: str | None = None,
) -> dict[str, Any]:
    ensure_chat(chat_id)
    now = _utc_now()
    ocr_list = ocr_pages or []
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO documents
                (id, chat_id, filename, file_hash, doc_type, page_count, chunk_count,
                 table_count, ocr_pages_json, stored_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                chat_id,
                filename,
                file_hash,
                doc_type,
                page_count,
                chunk_count,
                table_count,
                json.dumps(ocr_list),
                stored_path,
                now,
            ),
        )
        conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
    return {
        "id": doc_id,
        "chat_id": chat_id,
        "filename": filename,
        "doc_type": doc_type,
        "page_count": page_count,
        "chunk_count": chunk_count,
        "table_count": table_count,
        "ocr_pages": ocr_list,
        "created_at": now,
    }


def list_documents(chat_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM documents WHERE chat_id = ? ORDER BY created_at DESC",
            (chat_id,),
        ).fetchall()
    docs = []
    for r in rows:
        item = dict(r)
        item["ocr_pages"] = json.loads(item.pop("ocr_pages_json") or "[]")
        item.pop("stored_path", None)
        docs.append(item)
    return docs


def get_document(chat_id: str, doc_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE chat_id = ? AND id = ? LIMIT 1",
            (chat_id, doc_id),
        ).fetchone()
    if not row:
        return None
    item = dict(row)
    item["ocr_pages"] = json.loads(item.pop("ocr_pages_json") or "[]")
    return item


def delete_document_record(chat_id: str, doc_id: str) -> str | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT stored_path FROM documents WHERE chat_id = ? AND id = ? LIMIT 1",
            (chat_id, doc_id),
        ).fetchone()
        if not row:
            return None
        stored_path = row["stored_path"]
        conn.execute(
            "DELETE FROM documents WHERE chat_id = ? AND id = ?",
            (chat_id, doc_id),
        )
    return stored_path