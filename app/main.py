import base64
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.templating import Jinja2Templates
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from app import db
from app.agent import run_agent_stream, verify_grounding
from app.ingest import render_pdf_page_png
from app.rag import (
    UPLOADS_DIR,
    clear_documents,
    delete_document,
    format_context_with_citations,
    index_pdf_v2,
    index_text_v2,
    retrieve_hybrid,
)

load_dotenv()
db.init_db()

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"

app = FastAPI(title="GenAI RAG Agent v2.0")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_PDF_BYTES = 25 * 1024 * 1024
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}

ALLOWED_MODELS = {
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
}
DEFAULT_MODEL = "gemini-4-hydrogen"
FALLBACK_ORDER = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]
FAST_HELPER_ORDER = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]
ALLOWED_RETRIEVAL_MODES = {"dense", "hybrid", "hybrid_rerank"}
RETRYABLE_CODES = {429, 500, 503, 504}

_FOLLOWUP_RE = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|above|previous|earlier|same|"
    r"more|elaborate|explain further|summarize that|what about|how about|why|also)\b",
    re.IGNORECASE,
)


class ChatCreateRequest(BaseModel):
    id: str | None = None
    title: str = "New chat"


class ChatRenameRequest(BaseModel):
    title: str


class SeedMessageRequest(BaseModel):
    role: str = "assistant"
    text: str


class QueryRequest(BaseModel):
    prompt: str
    chat_id: str = "default"
    model: str | None = None
    retrieval_mode: str = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)
    doc_id_filter: str | None = None
    use_history: bool = True
    agent_mode: bool = False
    verify_grounding: bool = True
    persist_user: bool = True
    replace_last_assistant: bool = False
    image_data: str | None = None
    image_mime_type: str | None = None


class TextNoteRequest(BaseModel):
    text: str
    name: str | None = None
    chat_id: str = "default"


def _normalize_chat_id(chat_id: str | None) -> str:
    return (chat_id or "default").strip() or "default"


def _get_api_key() -> str | None:
    return os.getenv("GEMINI_API_KEY")


def _generate_text_with_fallback(
    client: genai.Client,
    contents: Any,
    model_order: list[str],
    system_instruction: str | None = None,
) -> tuple[str, str | None]:
    config = (
        types.GenerateContentConfig(system_instruction=system_instruction)
        if system_instruction
        else None
    )
    for idx, candidate in enumerate(model_order):
        try:
            kwargs: dict[str, Any] = {"model": candidate, "contents": contents}
            if config is not None:
                kwargs["config"] = config
            resp = client.models.generate_content(**kwargs)
            return (resp.text or "").strip(), candidate
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code in RETRYABLE_CODES and idx < len(model_order) - 1:
                time.sleep(0.5)
                continue
            return "", None
        except Exception:
            return "", None
    return "", None


def _make_ocr_callback(api_key: str):
    client = genai.Client(api_key=api_key)

    def _ocr_page(png_bytes: bytes, page_num: int) -> str:
        prompt = (
            f"Transcribe all legible text from page {page_num} verbatim. "
            "Format tables as Markdown tables and mathematical equations as LaTeX. "
            "Output only the transcribed content with no preamble."
        )
        contents = [
            prompt,
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
        ]
        text, used = _generate_text_with_fallback(client, contents, FAST_HELPER_ORDER)
        if text and used:
            print(f"[ocr] Transcribed page {page_num} using {used}")
        return text

    return _ocr_page


def _needs_query_rewrite(prompt: str, history: list[dict[str, str]]) -> bool:
    if not history:
        return False
    cleaned = prompt.strip()
    if len(cleaned.split()) <= 8:
        return True
    return bool(_FOLLOWUP_RE.search(cleaned))


def _rewrite_query(
    client: genai.Client,
    prompt: str,
    history: list[dict[str, str]],
) -> str:
    recent_turns = history[-4:]
    transcript = "\n".join(
        f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['text'][:350]}"
        for t in recent_turns
    )
    rewrite_prompt = (
        f"Conversation history:\n{transcript}\n\n"
        f"Latest user question: {prompt}\n\n"
        "Rewrite the latest question as one concise, standalone search query for "
        "document retrieval (keeping any exact names, numbers, model IDs, or acronyms). "
        "If the question is already standalone, return it unchanged. Output ONLY the query."
    )
    rewritten, _ = _generate_text_with_fallback(client, rewrite_prompt, FAST_HELPER_ORDER)
    if not rewritten or len(rewritten) > 300:
        return prompt
    return rewritten.strip().strip('"').strip("'")


def _delete_last_assistant_message(chat_id: str) -> None:
    with db.get_conn() as conn:
        row = conn.execute(
            "SELECT id, role FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT 1",
            (chat_id,),
        ).fetchone()
        if row and row["role"] == "assistant":
            conn.execute("DELETE FROM messages WHERE id = ?", (row["id"],))


def _build_conversation_contents(
    history: list[dict[str, str]],
    user_turn_prompt: str,
    image_bytes: bytes | None = None,
    image_mime_type: str | None = None,
) -> tuple[list[types.Content], str | None]:
    leading_greeting: str | None = None
    contents: list[types.Content] = []

    for turn in history:
        role = "user" if turn["role"] == "user" else "model"
        text = (turn["text"] or "").strip()
        if not text:
            continue
        if not contents and role == "model":
            leading_greeting = text if leading_greeting is None else f"{leading_greeting}\n{text}"
            continue
        if contents and contents[-1].role == role:
            prev_text = contents[-1].parts[0].text or ""
            contents[-1] = types.Content(
                role=role,
                parts=[types.Part.from_text(text=f"{prev_text}\n\n{text}")],
            )
        else:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

    current_parts = [types.Part.from_text(text=user_turn_prompt)]
    if image_bytes and image_mime_type:
        current_parts.append(
            types.Part.from_bytes(data=image_bytes, mime_type=image_mime_type)
        )

    if contents and contents[-1].role == "user":
        contents[-1].parts.extend(current_parts)
    else:
        contents.append(types.Content(role="user", parts=current_parts))

    return contents, leading_greeting


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


# ---------------------------------------------------------------------------
# Chat Persistence API
# ---------------------------------------------------------------------------
@app.get("/api/chats")
async def api_list_chats():
    return {"chats": db.list_chats()}


@app.post("/api/chats")
async def api_create_chat(payload: ChatCreateRequest):
    chat_id = (payload.id or f"c_{int(time.time() * 1000)}").strip()
    chat = db.create_chat(chat_id=chat_id, title=(payload.title or "New chat").strip()[:80])
    return {"chat": {**chat, "doc_count": 0}}


@app.patch("/api/chats/{chat_id}")
async def api_rename_chat(chat_id: str, payload: ChatRenameRequest):
    key = _normalize_chat_id(chat_id)
    db.ensure_chat(key)
    db.rename_chat(key, payload.title[:80])
    return {"id": key, "title": payload.title.strip()[:80] or "New chat"}


@app.delete("/api/chats/{chat_id}")
async def api_delete_chat(chat_id: str):
    key = _normalize_chat_id(chat_id)
    stored_paths = db.delete_chat(key)
    clear_documents(key)
    for raw_path in stored_paths:
        try:
            p = Path(raw_path).resolve()
            if UPLOADS_DIR.resolve() in p.parents:
                p.unlink(missing_ok=True)
                if p.parent.exists() and not any(p.parent.iterdir()):
                    p.parent.rmdir()
        except Exception:
            pass
    return {"deleted": True, "id": key}


@app.get("/api/chats/{chat_id}/messages")
async def api_get_messages(chat_id: str):
    key = _normalize_chat_id(chat_id)
    db.ensure_chat(key)
    return {"messages": db.get_messages(key)}


@app.post("/api/chats/{chat_id}/messages")
async def api_seed_message(chat_id: str, payload: SeedMessageRequest):
    key = _normalize_chat_id(chat_id)
    role = payload.role if payload.role in ("user", "assistant") else "assistant"
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message text cannot be empty.")
    msg_id = db.add_message(chat_id=key, role=role, content=text)
    return {"id": msg_id, "role": role, "text": text}


# ---------------------------------------------------------------------------
# Document Management & Visual Page Preview API
# ---------------------------------------------------------------------------
@app.get("/api/chats/{chat_id}/documents")
async def api_list_documents(chat_id: str):
    key = _normalize_chat_id(chat_id)
    return {"documents": db.list_documents(key)}


@app.delete("/api/chats/{chat_id}/documents/{doc_id}")
async def api_delete_document(chat_id: str, doc_id: str):
    key = _normalize_chat_id(chat_id)
    removed = delete_document(key, doc_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found in this chat.")
    return {"deleted": True, "doc_id": doc_id}


@app.get("/api/documents/{doc_id}/page/{page_num}")
async def api_get_document_page(
    doc_id: str,
    page_num: int,
    chat_id: str = Query(...),
):
    key = _normalize_chat_id(chat_id)
    doc = db.get_document(key, doc_id)
    if not doc or doc.get("doc_type") != "pdf" or not doc.get("stored_path"):
        raise HTTPException(status_code=404, detail="PDF document not found.")

    pdf_path = Path(doc["stored_path"]).resolve()
    if UPLOADS_DIR.resolve() not in pdf_path.parents or not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="Stored PDF file is unavailable.")

    try:
        png_bytes = render_pdf_page_png(pdf_path, page_num=page_num, dpi=150)
    except IndexError:
        raise HTTPException(status_code=404, detail="Requested page number is out of range.")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not render PDF page: {exc}") from exc

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    chat_id: str = Form("default"),
    enable_ocr: str = Form("true"),
):
    key = _normalize_chat_id(chat_id)
    file_name = Path(file.filename or "upload").name
    is_pdf = file_name.lower().endswith(".pdf")

    if not is_pdf and file.content_type not in IMAGE_TYPES:
        raise HTTPException(status_code=400, detail="Upload a PDF, JPG, PNG, or WebP image.")

    if not is_pdf:
        image_bytes = await file.read(MAX_IMAGE_BYTES + 1)
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=400, detail="Image is too large. Use an image under 8 MB.")
        return {"message": "Image ready for analysis", "type": "image", "name": file_name}

    temp_dir = BASE_DIR.parent / "temp"
    temp_dir.mkdir(exist_ok=True)
    temp_path: Path | None = None
    try:
        total_written = 0
        with tempfile.NamedTemporaryFile(dir=temp_dir, suffix=".pdf", delete=False) as buffer:
            temp_path = Path(buffer.name)
            while True:
                block = await file.read(65536)
                if not block:
                    break
                total_written += len(block)
                if total_written > MAX_PDF_BYTES:
                    raise HTTPException(status_code=400, detail="PDF is too large. Use a PDF under 25 MB.")
                buffer.write(block)

        ocr_cb = None
        api_key = _get_api_key()
        if enable_ocr.lower() in ("true", "1", "yes") and api_key:
            ocr_cb = _make_ocr_callback(api_key)

        result = index_pdf_v2(
            file_path=temp_path,
            source_name=file_name,
            chat_id=key,
            ocr_callback=ocr_cb,
            keep_file_copy=True,
        )
        if not result.get("chunks"):
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in this PDF (even after OCR check).",
            )

        return {
            "message": "Already indexed in this chat." if result.get("duplicate") else "PDF indexed successfully.",
            "type": "pdf",
            "doc_id": result.get("id"),
            "name": file_name,
            "chunks": int(result.get("chunks", 0)),
            "page_count": int(result.get("page_count", 0)),
            "table_count": int(result.get("table_count", 0)),
            "ocr_pages": result.get("ocr_pages", []),
            "duplicate": bool(result.get("duplicate", False)),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process this PDF: {exc}") from exc
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)


@app.post("/api/note")
async def upload_note(note: TextNoteRequest):
    text = note.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Add some text before saving the note.")
    key = _normalize_chat_id(note.chat_id)
    name = (note.name or "Quick note").strip() or "Quick note"
    result = index_text_v2(text=text, name=name, chat_id=key)
    return {
        "message": "Note indexed successfully.",
        "type": "note",
        "doc_id": result.get("id"),
        "chunks": int(result.get("chunks", 0)),
        "name": name,
        "page_count": 1,
        "table_count": 0,
        "ocr_pages": [],
    }


# ---------------------------------------------------------------------------
# Streaming RAG + Agentic Research Mode API
# ---------------------------------------------------------------------------
@app.post("/api/chat")
async def chat_stream(request_data: QueryRequest):
    def sse(event_type: str, payload: dict[str, Any]) -> str:
        return f"data: {json.dumps({'type': event_type, **payload})}\n\n"

    def generate_stream():
        api_key = _get_api_key()
        if not api_key:
            yield sse("error", {"message": "GEMINI_API_KEY missing from environment."})
            return

        chat_id = _normalize_chat_id(request_data.chat_id)
        db.ensure_chat(chat_id)
        prompt = request_data.prompt.strip()
        if not prompt:
            yield sse("error", {"message": "Prompt cannot be empty."})
            return

        model_name = (
            request_data.model if request_data.model in ALLOWED_MODELS else DEFAULT_MODEL
        )
        models_to_try = [model_name] + [m for m in FALLBACK_ORDER if m != model_name]
        retrieval_mode = (
            request_data.retrieval_mode
            if request_data.retrieval_mode in ALLOWED_RETRIEVAL_MODES
            else "hybrid_rerank"
        )
        doc_id_filter = (
            request_data.doc_id_filter.strip()
            if request_data.doc_id_filter and request_data.doc_id_filter.strip() not in ("", "all")
            else None
        )

        # Decode image before persisting user message
        image_bytes: bytes | None = None
        image_mime_type: str | None = None
        if request_data.image_data:
            if request_data.image_mime_type not in IMAGE_TYPES:
                yield sse("error", {"message": "Unsupported image format. Use JPG, PNG, or WebP."})
                return
            try:
                image_bytes = base64.b64decode(request_data.image_data, validate=True)
            except Exception:
                yield sse("error", {"message": "Invalid image payload."})
                return
            if len(image_bytes) > MAX_IMAGE_BYTES:
                yield sse("error", {"message": "Image is too large. Use an image under 8 MB."})
                return
            image_mime_type = request_data.image_mime_type

        if request_data.replace_last_assistant:
            _delete_last_assistant_message(chat_id)

        raw_history = db.get_recent_history(chat_id, limit=10) if request_data.use_history else []
        if not request_data.persist_user and raw_history and raw_history[-1]["role"] == "user":
            raw_history = raw_history[:-1]

        if request_data.persist_user:
            existing_msgs = db.get_messages(chat_id)
            if not any(m["role"] == "user" for m in existing_msgs):
                short_title = prompt[:42] + ("…" if len(prompt) > 42 else "")
                chats = {c["id"]: c for c in db.list_chats()}
                if chats.get(chat_id, {}).get("title", "New chat") == "New chat":
                    db.rename_chat(chat_id, short_title)
            db.add_message(chat_id=chat_id, role="user", content=prompt)

        client = genai.Client(api_key=api_key)
        base_sys = (
            "You are a helpful, precise Applied GenAI workspace assistant. "
            "Format structured answers cleanly using Markdown. "
            "Use LaTeX ($...$ for inline, $$...$$ for display) for mathematical equations."
        )

        # ---- Branch A: Agentic Research Mode (Tool Calling Loop) ----
        if request_data.agent_mode:
            contents, leading_greeting = _build_conversation_contents(
                history=raw_history,
                user_turn_prompt=prompt,
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
            )
            if leading_greeting:
                base_sys += f'\n\nContext: This chat began with your opening prompt: "{leading_greeting}"'

            final_payload: dict[str, Any] | None = None
            for ev_type, payload in run_agent_stream(
                client=client,
                chat_id=chat_id,
                initial_contents=contents,
                models_to_try=models_to_try,
                retrieval_mode=retrieval_mode,
                top_k=request_data.top_k,
                doc_id_filter=doc_id_filter,
                system_instruction=base_sys,
                retryable_codes=RETRYABLE_CODES,
            ):
                if ev_type == "final_ready":
                    final_payload = payload
                elif ev_type == "error":
                    err_msg = payload.get("message", "Agent failed.")
                    db.add_message(chat_id=chat_id, role="assistant", content="", error=err_msg)
                    yield sse("error", {"message": err_msg})
                    return
                else:
                    yield sse(ev_type, payload)

            if not final_payload:
                return

            final_text = final_payload["text"]
            citations = final_payload["citations"]
            trace = final_payload["trace"]
            used_model = final_payload["model_used"]
            tool_outputs = final_payload["tool_outputs"]

            if request_data.verify_grounding and citations and final_text:
                yield sse("grounding_status", {"status": "checking"})
                report = verify_grounding(
                    client=client,
                    question=prompt,
                    answer=final_text,
                    citations=citations,
                    tool_outputs=tool_outputs,
                    model_order=FAST_HELPER_ORDER,
                    retryable_codes=RETRYABLE_CODES,
                )
                trace["grounding"] = report
                yield sse("grounding", {"report": report})

            msg_id = db.add_message(
                chat_id=chat_id,
                role="assistant",
                content=final_text,
                citations=citations or None,
                trace=trace,
                model_used=used_model,
            )
            yield sse(
                "done",
                {
                    "message_id": msg_id,
                    "model_used": used_model,
                    "citations": citations,
                    "trace": trace,
                },
            )
            return

        # ---- Branch B: Standard Single-Pass Hybrid RAG (Fast Streaming) ----
        chat_docs = db.list_documents(chat_id)
        doc_page_counts = {
            d["id"]: int(d.get("page_count", 0))
            for d in chat_docs
            if d.get("doc_type") == "pdf"
        }
        citations: list[dict[str, Any]] = []
        trace: dict[str, Any] | None = None
        retrieved_context = ""

        if chat_docs:
            effective_query = prompt
            rewritten = False
            if request_data.use_history and _needs_query_rewrite(prompt, raw_history):
                candidate_q = _rewrite_query(client, prompt, raw_history)
                if candidate_q and candidate_q.lower() != prompt.lower():
                    effective_query = candidate_q
                    rewritten = True

            ret = retrieve_hybrid(
                query=effective_query,
                chat_id=chat_id,
                final_k=request_data.top_k,
                mode=retrieval_mode,
                doc_id_filter=doc_id_filter,
            )
            chunks = ret["chunks"]
            trace = ret["trace"]
            trace["agent_mode"] = False
            trace["effective_query"] = effective_query
            trace["query_rewritten"] = rewritten
            trace["doc_filter"] = doc_id_filter

            if chunks:
                retrieved_context = format_context_with_citations(chunks)
                for c in chunks:
                    doc_id = c.get("doc_id", "")
                    citations.append(
                        {
                            "citation_id": c["citation_id"],
                            "doc_id": doc_id,
                            "source": c["source"],
                            "page": c["page"],
                            "total_pages": doc_page_counts.get(doc_id, 0),
                            "element_type": c["element_type"],
                            "text": c["text"][:2200],
                            "dense_rank": c.get("dense_rank"),
                            "dense_score": c.get("dense_score"),
                            "bm25_rank": c.get("bm25_rank"),
                            "bm25_score": c.get("bm25_score"),
                            "rrf_score": c.get("rrf_score"),
                            "rerank_score": c.get("rerank_score"),
                            "can_preview_page": doc_id in doc_page_counts and c["element_type"] != "note",
                        }
                    )

        sys_parts = [base_sys]
        if retrieved_context:
            sys_parts.append(
                "When answering using the provided document excerpts, cite each factual "
                "claim inline with exact bracket tags like [S1] or [S2] (matching the labels "
                "below). Do not invent citation IDs. If the retrieved excerpts are unrelated "
                "to the user's question (for example general coding, brainstorming, or resume "
                "writing), ignore them completely and answer normally with no [S#] citations."
            )

        user_turn_prompt = (
            f"Retrieved document excerpts for this chat:\n{retrieved_context}\n\n"
            f"User Question: {prompt}"
            if retrieved_context
            else prompt
        )
        contents, leading_greeting = _build_conversation_contents(
            history=raw_history,
            user_turn_prompt=user_turn_prompt,
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
        )
        if leading_greeting:
            sys_parts.append(
                f'Context: This chat began with your opening prompt: "{leading_greeting}"'
            )

        config = types.GenerateContentConfig(system_instruction="\n\n".join(sys_parts))
        yield sse("meta", {"chat_id": chat_id, "citations": citations, "trace": trace})

        try:
            last_error: Any = None
            for idx, candidate_model in enumerate(models_to_try):
                sent_any_chunk = False
                full_text_parts: list[str] = []
                try:
                    response = client.models.generate_content_stream(
                        model=candidate_model,
                        contents=contents,
                        config=config,
                    )
                    for chunk in response:
                        if chunk.text:
                            sent_any_chunk = True
                            full_text_parts.append(chunk.text)
                            yield sse("chunk", {"text": chunk.text})

                    if candidate_model != model_name:
                        print(f"[fallback] '{model_name}' busy; answered with '{candidate_model}'")

                    final_text = "".join(full_text_parts)
                    if request_data.verify_grounding and citations and final_text and trace is not None:
                        yield sse("grounding_status", {"status": "checking"})
                        report = verify_grounding(
                            client=client,
                            question=prompt,
                            answer=final_text,
                            citations=citations,
                            tool_outputs=[],
                            model_order=FAST_HELPER_ORDER,
                            retryable_codes=RETRYABLE_CODES,
                        )
                        trace["grounding"] = report
                        yield sse("grounding", {"report": report})

                    msg_id = db.add_message(
                        chat_id=chat_id,
                        role="assistant",
                        content=final_text,
                        citations=citations or None,
                        trace=trace,
                        model_used=candidate_model,
                    )
                    yield sse(
                        "done",
                        {
                            "message_id": msg_id,
                            "model_used": candidate_model,
                            "citations": citations,
                            "trace": trace,
                        },
                    )
                    return
                except errors.APIError as exc:
                    last_error = exc
                    code = getattr(exc, "code", None)
                    if not sent_any_chunk and code in RETRYABLE_CODES:
                        print(f"[fallback] '{candidate_model}' returned HTTP {code}; trying next model...")
                        if idx < len(models_to_try) - 1:
                            time.sleep(0.8)
                        continue
                    err_msg = f"Model '{candidate_model}' failed: {exc}"
                    db.add_message(
                        chat_id=chat_id,
                        role="assistant",
                        content="".join(full_text_parts),
                        error=err_msg,
                        citations=citations or None,
                        trace=trace,
                        model_used=candidate_model,
                    )
                    yield sse("error", {"message": err_msg})
                    return

            err_msg = f"All free-tier models are temporarily busy ({last_error}). Please try again shortly."
            db.add_message(chat_id=chat_id, role="assistant", content="", error=err_msg)
            yield sse("error", {"message": err_msg})
        except Exception as exc:
            err_msg = str(exc)
            db.add_message(chat_id=chat_id, role="assistant", content="", error=err_msg)
            yield sse("error", {"message": err_msg})

    return StreamingResponse(generate_stream(), media_type="text/event-stream")