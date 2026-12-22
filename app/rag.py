import hashlib
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app import db
from app.ingest import (
    OCRCallback,
    chunk_plain_text,
    compute_file_hash,
    extract_pdf,
)

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CHROMA_DIR = DATA_DIR / "chroma"
UPLOADS_DIR = DATA_DIR / "uploads"
FLASHRANK_CACHE_DIR = DATA_DIR / "flashrank_cache"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "ms-marco-MiniLM-L-12-v2"

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-./]*")

_model_lock = threading.Lock()
_embedder: SentenceTransformer | None = None
_reranker: Any = None
_reranker_attempted = False

_chroma_lock = threading.Lock()
_chroma_client: chromadb.PersistentClient | None = None

_bm25_lock = threading.Lock()
# chat_id -> (ids, docs, metadatas, BM25Okapi)
_bm25_cache: dict[str, tuple[list[str], list[str], list[dict[str, Any]], BM25Okapi]] = {}

# Initialize SQLite tables immediately on import
db.init_db()


def _normalize_chat_id(chat_id: str | None) -> str:
    return (chat_id or "default").strip() or "default"


def _collection_name(chat_id: str) -> str:
    digest = hashlib.sha256(chat_id.encode("utf-8")).hexdigest()[:24]
    return f"chat_{digest}"


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        with _model_lock:
            if _embedder is None:
                hf_token = os.getenv("HF_TOKEN")
                kwargs = {"token": hf_token} if hf_token else {}
                _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, **kwargs)
    return _embedder


def _get_reranker():
    global _reranker, _reranker_attempted
    if _reranker_attempted:
        return _reranker
    with _model_lock:
        if not _reranker_attempted:
            _reranker_attempted = True
            try:
                from flashrank import Ranker

                FLASHRANK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                _reranker = Ranker(
                    model_name=RERANKER_MODEL_NAME,
                    cache_dir=str(FLASHRANK_CACHE_DIR),
                )
            except Exception as exc:
                print(f"[rag] FlashRank reranker unavailable, falling back to RRF: {exc}")
                _reranker = None
    return _reranker


def _get_chroma() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        with _chroma_lock:
            if _chroma_client is None:
                CHROMA_DIR.mkdir(parents=True, exist_ok=True)
                _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _chroma_client


def _get_collection(chat_id: str, create: bool = True):
    key = _normalize_chat_id(chat_id)
    name = _collection_name(key)
    client = _get_chroma()
    if create:
        return client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
    try:
        return client.get_collection(name=name)
    except Exception:
        return None


def _invalidate_bm25(chat_id: str | None = None) -> None:
    with _bm25_lock:
        if chat_id is None:
            _bm25_cache.clear()
        else:
            _bm25_cache.pop(_normalize_chat_id(chat_id), None)


def _get_bm25_index(
    chat_id: str,
) -> tuple[list[str], list[str], list[dict[str, Any]], BM25Okapi] | None:
    key = _normalize_chat_id(chat_id)
    with _bm25_lock:
        cached = _bm25_cache.get(key)
    if cached is not None:
        return cached

    col = _get_collection(key, create=False)
    if col is None or col.count() == 0:
        return None

    data = col.get(include=["documents", "metadatas"])
    ids = data.get("ids") or []
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    if not ids:
        return None

    tokenized = [_tokenize(doc) or ["_empty_"] for doc in docs]
    bm25 = BM25Okapi(tokenized)
    bm25.idf = {w: max(v, 0.01) for w, v in bm25.idf.items()}
    entry = (ids, docs, metas, bm25)
    with _bm25_lock:
        _bm25_cache[key] = entry
    return entry


def _embed_texts(texts: list[str]) -> list[list[float]]:
    model = _get_embedder()
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def index_pdf_v2(
    file_path: str | Path,
    source_name: str,
    chat_id: str = "default",
    ocr_callback: OCRCallback | None = None,
    keep_file_copy: bool = True,
) -> dict[str, Any]:
    """Ingest a PDF with table extraction, dedup, and persistent ChromaDB + SQLite tracking."""
    key = _normalize_chat_id(chat_id)
    db.ensure_chat(key)

    file_hash = compute_file_hash(file_path)
    existing = db.get_document_by_hash(key, file_hash)
    if existing is not None:
        return {
            **existing,
            "duplicate": True,
            "chunks": existing["chunk_count"],
        }

    ingested = extract_pdf(file_path, source_name=source_name, ocr_callback=ocr_callback)
    if not ingested.chunks:
        return {
            "duplicate": False,
            "chunks": 0,
            "chunk_count": 0,
            "page_count": ingested.page_count,
            "table_count": ingested.table_count,
            "ocr_pages": ingested.ocr_pages,
        }

    doc_id = f"doc_{uuid.uuid4().hex[:12]}"
    stored_path: str | None = None
    if keep_file_copy:
        safe_chat_dir = UPLOADS_DIR / _collection_name(key)
        safe_chat_dir.mkdir(parents=True, exist_ok=True)
        dest = safe_chat_dir / f"{doc_id}.pdf"
        shutil.copy2(str(file_path), str(dest))
        stored_path = str(dest)

    texts = [c.text for c in ingested.chunks]
    embeddings = _embed_texts(texts)
    ids = [f"{doc_id}_{c.chunk_index}" for c in ingested.chunks]
    metadatas = [
        {
            "doc_id": doc_id,
            "chat_id": key,
            "source": c.source,
            "page": c.page,
            "element_type": c.element_type,
            "chunk_index": c.chunk_index,
        }
        for c in ingested.chunks
    ]

    col = _get_collection(key, create=True)
    col.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
    _invalidate_bm25(key)

    record = db.register_document(
        doc_id=doc_id,
        chat_id=key,
        filename=source_name,
        doc_type="pdf",
        page_count=ingested.page_count,
        chunk_count=len(ingested.chunks),
        table_count=ingested.table_count,
        ocr_pages=ingested.ocr_pages,
        file_hash=file_hash,
        stored_path=stored_path,
    )
    return {**record, "duplicate": False, "chunks": len(ingested.chunks)}


def index_text_v2(
    text: str,
    name: str = "Quick note",
    chat_id: str = "default",
) -> dict[str, Any]:
    key = _normalize_chat_id(chat_id)
    db.ensure_chat(key)

    chunks = chunk_plain_text(text, source_name=name, element_type="note")
    if not chunks:
        return {"chunks": 0, "chunk_count": 0}

    doc_id = f"note_{uuid.uuid4().hex[:12]}"
    texts = [c.text for c in chunks]
    embeddings = _embed_texts(texts)
    ids = [f"{doc_id}_{c.chunk_index}" for c in chunks]
    metadatas = [
        {
            "doc_id": doc_id,
            "chat_id": key,
            "source": c.source,
            "page": 1,
            "element_type": "note",
            "chunk_index": c.chunk_index,
        }
        for c in chunks
    ]

    col = _get_collection(key, create=True)
    col.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
    _invalidate_bm25(key)

    record = db.register_document(
        doc_id=doc_id,
        chat_id=key,
        filename=name,
        doc_type="note",
        page_count=1,
        chunk_count=len(chunks),
        table_count=0,
        ocr_pages=[],
    )
    return {**record, "chunks": len(chunks)}


def delete_document(chat_id: str, doc_id: str) -> bool:
    """Remove a single document from ChromaDB, SQLite, disk, and BM25 cache."""
    key = _normalize_chat_id(chat_id)
    stored_path = db.delete_document_record(key, doc_id)
    if stored_path is None:
        doc_meta = db.get_document(key, doc_id)
        if doc_meta is None:
            # Attempt vector cleanup only if caller passed an orphan doc_id
            col = _get_collection(key, create=False)
            if col is None:
                return False
            existing = col.get(where={"doc_id": doc_id})
            if not existing.get("ids"):
                return False
            col.delete(where={"doc_id": doc_id})
            _invalidate_bm25(key)
            return True

    col = _get_collection(key, create=False)
    if col is not None:
        try:
            col.delete(where={"doc_id": doc_id})
        except Exception:
            pass
    _invalidate_bm25(key)

    if stored_path:
        try:
            Path(stored_path).unlink(missing_ok=True)
        except Exception:
            pass
    return True


def clear_documents(chat_id: str | None = None) -> None:
    """Delete one chat's persistent ChromaDB collection (or all collections if None)."""
    client = _get_chroma()
    if chat_id is None:
        for col in client.list_collections():
            try:
                client.delete_collection(col.name)
            except Exception:
                pass
        _invalidate_bm25(None)
        return

    key = _normalize_chat_id(chat_id)
    try:
        client.delete_collection(_collection_name(key))
    except Exception:
        pass
    _invalidate_bm25(key)


def retrieve_hybrid(
    query: str,
    chat_id: str = "default",
    dense_k: int = 20,
    bm25_k: int = 20,
    final_k: int = 5,
    rrf_k: int = 60,
    mode: str = "hybrid_rerank",  # "dense" | "hybrid" | "hybrid_rerank"
    doc_id_filter: str | None = None,
) -> dict[str, Any]:
    """
    Retrieve passages using selectable pipeline mode and return both chunks and trace metrics.
    Modes:
      - 'dense': vector similarity only (v1 baseline)
      - 'hybrid': Dense + BM25 fused with Reciprocal Rank Fusion (Cormack 2009)
      - 'hybrid_rerank': Hybrid RRF followed by FlashRank cross-encoder reranking
    """
    t0 = time.perf_counter()
    key = _normalize_chat_id(chat_id)
    if not query or not query.strip():
        return {"chunks": [], "trace": {"mode": mode, "total_chunks_in_chat": 0, "latency_ms": 0.0}}

    col = _get_collection(key, create=False)
    if col is None:
        return {"chunks": [], "trace": {"mode": mode, "total_chunks_in_chat": 0, "latency_ms": 0.0}}

    total_chunks = col.count()
    if total_chunks == 0:
        return {"chunks": [], "trace": {"mode": mode, "total_chunks_in_chat": 0, "latency_ms": 0.0}}

    timings: dict[str, float] = {}
    candidates: dict[str, dict[str, Any]] = {}

    # 1. Dense semantic search (ChromaDB cosine distance)
    td0 = time.perf_counter()
    query_vec = _embed_texts([query])[0]
    n_dense = min(dense_k, total_chunks)
    where_clause = {"doc_id": doc_id_filter} if doc_id_filter else None
    dense_res = col.query(
        query_embeddings=[query_vec],
        n_results=n_dense,
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )
    dense_ids = (dense_res.get("ids") or [[]])[0]
    dense_docs = (dense_res.get("documents") or [[]])[0]
    dense_metas = (dense_res.get("metadatas") or [[]])[0]
    dense_dists = (dense_res.get("distances") or [[]])[0]

    for rank, (cid, doc_text, meta, dist) in enumerate(
        zip(dense_ids, dense_docs, dense_metas, dense_dists), start=1
    ):
        sim = round(max(0.0, 1.0 - float(dist)), 4)
        candidates[cid] = {
            "chunk_id": cid,
            "text": doc_text,
            "source": (meta or {}).get("source", "document"),
            "page": int((meta or {}).get("page", 1)),
            "element_type": (meta or {}).get("element_type", "text"),
            "doc_id": (meta or {}).get("doc_id", ""),
            "dense_rank": rank,
            "dense_score": sim,
            "bm25_rank": None,
            "bm25_score": None,
            "rrf_score": 0.0,
            "rerank_score": None,
        }
    timings["dense_ms"] = round((time.perf_counter() - td0) * 1000, 1)

    bm25_hits = 0
    # 2. Sparse lexical search (BM25Okapi) + Reciprocal Rank Fusion
    if mode in ("hybrid", "hybrid_rerank"):
        tb0 = time.perf_counter()
        bm25_entry = _get_bm25_index(key)
        if bm25_entry is not None:
            all_ids, all_docs, all_metas, bm25 = bm25_entry
            q_tokens = _tokenize(query)
            if q_tokens:
                scores = bm25.get_scores(q_tokens)
                scored_indices = [
                    (idx, float(sc))
                    for idx, sc in enumerate(scores)
                    if sc > 0 and (
                        not doc_id_filter
                        or (all_metas[idx] or {}).get("doc_id") == doc_id_filter
                    )
                ]
                scored_indices.sort(key=lambda x: x[1], reverse=True)
                for rank, (idx, sc) in enumerate(scored_indices[:bm25_k], start=1):
                    bm25_hits += 1
                    cid = all_ids[idx]
                    meta = all_metas[idx] or {}
                    if cid not in candidates:
                        candidates[cid] = {
                            "chunk_id": cid,
                            "text": all_docs[idx],
                            "source": meta.get("source", "document"),
                            "page": int(meta.get("page", 1)),
                            "element_type": meta.get("element_type", "text"),
                            "doc_id": meta.get("doc_id", ""),
                            "dense_rank": None,
                            "dense_score": None,
                            "bm25_rank": rank,
                            "bm25_score": round(sc, 4),
                            "rrf_score": 0.0,
                            "rerank_score": None,
                        }
                    else:
                        candidates[cid]["bm25_rank"] = rank
                        candidates[cid]["bm25_score"] = round(sc, 4)

        for item in candidates.values():
            rrf = 0.0
            if item["dense_rank"] is not None:
                rrf += 1.0 / (rrf_k + item["dense_rank"])
            if item["bm25_rank"] is not None:
                rrf += 1.0 / (rrf_k + item["bm25_rank"])
            item["rrf_score"] = round(rrf, 6)

        ranked = sorted(candidates.values(), key=lambda x: x["rrf_score"], reverse=True)
        timings["bm25_rrf_ms"] = round((time.perf_counter() - tb0) * 1000, 1)
    else:
        ranked = sorted(candidates.values(), key=lambda x: x["dense_rank"] or 9999)

    # 3. Cross-Encoder Reranking (FlashRank ONNX on CPU)
    reranked = False
    if mode == "hybrid_rerank" and len(ranked) > 1:
        tr0 = time.perf_counter()
        ranker = _get_reranker()
        if ranker is not None:
            try:
                from flashrank import RerankRequest

                pool = ranked[: max(final_k * 4, 20)]
                passages = [{"id": i, "text": c["text"]} for i, c in enumerate(pool)]
                results = ranker.rerank(RerankRequest(query=query, passages=passages))
                reordered = []
                for res in results:
                    item = pool[res["id"]].copy()
                    item["rerank_score"] = round(float(res["score"]), 4)
                    reordered.append(item)
                ranked = reordered
                reranked = True
            except Exception as exc:
                print(f"[rag] Reranking skipped due to error: {exc}")
        timings["rerank_ms"] = round((time.perf_counter() - tr0) * 1000, 1)

    top_chunks = []
    for idx, chunk in enumerate(ranked[:final_k], start=1):
        chunk_copy = chunk.copy()
        chunk_copy["citation_id"] = f"S{idx}"
        top_chunks.append(chunk_copy)

    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "chunks": top_chunks,
        "trace": {
            "mode": mode,
            "reranked": reranked,
            "total_chunks_in_chat": total_chunks,
            "dense_candidates": len(dense_ids),
            "bm25_candidates": bm25_hits,
            "fused_candidates": len(candidates),
            "returned_chunks": len(top_chunks),
            "latency_ms": total_ms,
            "timings_ms": timings,
        },
    }


def format_context_with_citations(chunks: list[dict[str, Any]]) -> str:
    blocks = []
    for c in chunks:
        label = (
            f"[{c['citation_id']}] "
            f"(source: {c['source']} | page {c['page']} | type: {c['element_type']})"
        )
        blocks.append(f"{label}\n{c['text']}")
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Backward-compatible wrappers (so existing app/main.py keeps running cleanly)
# ---------------------------------------------------------------------------
def process_pdf(file_path: str, source_name: str | None = None, chat_id: str = "default") -> int:
    info = index_pdf_v2(
        file_path=file_path,
        source_name=source_name or Path(file_path).name,
        chat_id=chat_id,
    )
    return int(info.get("chunks", 0))


def process_text(text: str, name: str = "Quick note", chat_id: str = "default") -> int:
    info = index_text_v2(text=text, name=name, chat_id=chat_id)
    return int(info.get("chunks", 0))


def get_context(query: str, chat_id: str = "default", k: int = 5) -> str:
    result = retrieve_hybrid(query=query, chat_id=chat_id, final_k=k, mode="hybrid_rerank")
    return format_context_with_citations(result["chunks"])