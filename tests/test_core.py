import math
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import agent, db, ingest, main, rag


def _fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic unit-norm bag-of-tokens embedding for offline CI tests."""
    vectors = []
    for text in texts:
        vec = [0.1] * 8
        for token in (text or "").lower().split():
            idx = sum(ord(ch) for ch in token) % 8
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        vectors.append([v / norm for v in vec])
    return vectors


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(db, "DATA_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test_workspace.db")
    monkeypatch.setattr(rag, "DATA_DIR", tmp_path)
    monkeypatch.setattr(rag, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(rag, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(rag, "_chroma_client", None)
    monkeypatch.setattr(rag, "_embed_texts", _fake_embed)
    monkeypatch.setattr(rag, "_get_reranker", lambda: None)
    rag._invalidate_bm25(None)
    db.init_db()
    yield tmp_path
    rag._invalidate_bm25(None)
    rag._chroma_client = None


# ---------------------------------------------------------------------------
# AST Safe Math Evaluator Tests
# ---------------------------------------------------------------------------
def test_safe_eval_math_valid_expressions():
    assert agent.safe_eval_math("sum([2, 12, 7, 4, 12, 8])")["result"] == 45
    assert agent.safe_eval_math("100 * (12 + 12) / 45")["result"] == 53.333333
    assert agent.safe_eval_math("round(sqrt(144) + log10(1000), 2)")["result"] == 15
    assert agent.safe_eval_math("pow(2, 10)")["result"] == 1024


@pytest.mark.parametrize(
    "expr",
    [
        "",
        "__import__('os').system('echo nope')",
        "(1).__class__.__bases__",
        "pow(10, 1000000)",
        "1 / 0",
        "round(1.23, ndigits=1)",
        "open('secret.txt')",
    ],
)
def test_safe_eval_math_blocks_unsafe_or_invalid(expr: str):
    out = agent.safe_eval_math(expr)
    assert "error" in out
    assert "result" not in out


# ---------------------------------------------------------------------------
# Ingestion & PDF Utilities Tests
# ---------------------------------------------------------------------------
def test_split_markdown_table_repeats_header():
    header = "| Unit | Hours |\n| :--- | :---: |"
    rows = "\n".join(f"| Unit {i} | {i + 2} |" for i in range(1, 20))
    parts = ingest._split_markdown_table(f"{header}\n{rows}", max_chars=160)
    assert len(parts) >= 2
    for part in parts:
        assert part.startswith(header)


def test_extract_and_render_pdf(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    with pymupdf.open() as doc:
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Wireless Communication 3171004 syllabus page one with enough text.")
        p2 = doc.new_page()
        p2.insert_text((72, 72), "Schmidl-Cox OFDM timing acquisition algorithm on page two.")
        doc.save(str(pdf_path))

    res = ingest.extract_pdf(pdf_path, source_name="sample.pdf")
    assert res.page_count == 2
    assert len(res.chunks) >= 2
    assert {c.page for c in res.chunks} == {1, 2}

    png_bytes = ingest.render_pdf_page_png(pdf_path, page_num=1, dpi=72)
    assert png_bytes.startswith(b"\x89PNG")

    with pytest.raises(IndexError):
        ingest.render_pdf_page_png(pdf_path, page_num=3)


# ---------------------------------------------------------------------------
# SQLite Persistence, Hybrid RRF & Chat Isolation Tests
# ---------------------------------------------------------------------------
def test_db_chat_lifecycle_and_cascade(isolated_env: Path):
    chat = db.create_chat("c_test", "ECE Notes")
    assert chat["title"] == "ECE Notes"
    db.rename_chat("c_test", "Wireless Notes")
    db.add_message("c_test", "user", "Hello")
    db.add_message("c_test", "assistant", "Hi there", citations=[{"citation_id": "S1"}])

    msgs = db.get_messages("c_test")
    assert len(msgs) == 2
    assert msgs[1]["citations"][0]["citation_id"] == "S1"

    db.delete_chat("c_test")
    assert db.get_messages("c_test") == []
    assert all(c["id"] != "c_test" for c in db.list_chats())


def test_rag_chat_isolation_hybrid_and_delete(isolated_env: Path):
    d1 = rag.index_text_v2(
        "Schmidl-Cox algorithm handles OFDM symbol timing acquisition.",
        name="ofdm_doc",
        chat_id="chat_alpha",
    )
    d2 = rag.index_text_v2(
        "UART baud rate is 115200 bps on STM32 microcontrollers.",
        name="uart_doc",
        chat_id="chat_alpha",
    )
    rag.index_text_v2(
        "Top secret certificate belonging only to beta chat.",
        name="beta_secret",
        chat_id="chat_beta",
    )

    out_alpha = rag.retrieve_hybrid("Schmidl-Cox OFDM timing", chat_id="chat_alpha", mode="hybrid", final_k=3)
    assert out_alpha["chunks"]
    assert out_alpha["chunks"][0]["source"] == "ofdm_doc"
    assert out_alpha["chunks"][0]["bm25_score"] is not None
    assert out_alpha["chunks"][0]["rrf_score"] > 0
    assert all(c["source"] != "beta_secret" for c in out_alpha["chunks"])

    scoped = rag.retrieve_hybrid(
        "timing",
        chat_id="chat_alpha",
        mode="hybrid",
        doc_id_filter=d2["id"],
    )
    assert all(c["doc_id"] == d2["id"] for c in scoped["chunks"])

    assert rag.delete_document("chat_alpha", d1["id"]) is True
    remaining = db.list_documents("chat_alpha")
    assert [d["id"] for d in remaining] == [d2["id"]]


# ---------------------------------------------------------------------------
# FastAPI Endpoint Smoke Tests
# ---------------------------------------------------------------------------
def test_api_routes_smoke(isolated_env: Path):
    client = TestClient(main.app)

    home = client.get("/")
    assert home.status_code == 200
    assert "GenAI Agent" in home.text

    created = client.post("/api/chats", json={"title": "Test Chat"})
    assert created.status_code == 200
    chat_id = created.json()["chat"]["id"]

    renamed = client.patch(f"/api/chats/{chat_id}", json={"title": "Renamed Chat"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Renamed Chat"

    bad_note = client.post("/api/note", json={"text": "   ", "chat_id": chat_id})
    assert bad_note.status_code == 400

    bad_upload = client.post(
        "/api/upload",
        data={"chat_id": chat_id},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_upload.status_code == 400

    missing_page = client.get(f"/api/documents/does_not_exist/page/1?chat_id={chat_id}")
    assert missing_page.status_code == 404

    deleted = client.delete(f"/api/chats/{chat_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True