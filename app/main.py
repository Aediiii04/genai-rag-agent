import os
import json
import time
import shutil
import base64
import tempfile
from pathlib import Path
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from app.rag import process_pdf, process_text, get_context

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"

app = FastAPI()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

MAX_IMAGE_BYTES = 8 * 1024 * 1024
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
RETRYABLE_CODES = {429, 500, 503, 504}


class QueryRequest(BaseModel):
    prompt: str
    chat_id: str = "default"
    model: str | None = None
    temperature: float | None = None
    image_data: str | None = None
    image_mime_type: str | None = None


class TextNoteRequest(BaseModel):
    text: str
    name: str | None = None
    chat_id: str = "default"


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...), chat_id: str = Form("default")):
    file_name = file.filename or "upload"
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
        with tempfile.NamedTemporaryFile(dir=temp_dir, suffix=".pdf", delete=False) as buffer:
            temp_path = Path(buffer.name)
            shutil.copyfileobj(file.file, buffer)

        chunks_count = process_pdf(str(temp_path), source_name=file_name, chat_id=chat_id)
        if not chunks_count:
            raise HTTPException(status_code=400, detail="The PDF does not contain extractable text.")
        return {"message": "PDF processed successfully", "type": "pdf", "chunks": chunks_count, "name": file_name}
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
    name = (note.name or "Quick note").strip() or "Quick note"
    chunks_count = process_text(text, name, chat_id=note.chat_id)
    return {"message": "Note indexed successfully", "type": "note", "chunks": chunks_count, "name": name}


@app.post("/api/chat")
async def chat_stream(request_data: QueryRequest):
    def sse(event_type: str, payload: dict) -> str:
        return f"data: {json.dumps({'type': event_type, **payload})}\n\n"

    def generate_stream():
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            yield sse("error", {"message": "GEMINI_API_KEY missing from environment."})
            return

        model_name = request_data.model if request_data.model in ALLOWED_MODELS else DEFAULT_MODEL
        models_to_try = [model_name] + [m for m in FALLBACK_ORDER if m != model_name]

        retrieved_context = get_context(request_data.prompt, chat_id=request_data.chat_id)
        if retrieved_context:
            final_prompt = (
                f"Context from documents uploaded in this chat:\n{retrieved_context}\n\n"
                f"User Question: {request_data.prompt}\n"
                "If the context above is relevant to the user's question, answer using it. "
                "Otherwise, ignore the context and answer the question normally."
            )
        else:
            final_prompt = request_data.prompt

        try:
            client = genai.Client(api_key=api_key)
            contents = final_prompt
            if request_data.image_data:
                if request_data.image_mime_type not in IMAGE_TYPES:
                    yield sse("error", {"message": "Unsupported image format. Use JPG, PNG, or WebP."})
                    return
                image_bytes = base64.b64decode(request_data.image_data, validate=True)
                if len(image_bytes) > MAX_IMAGE_BYTES:
                    yield sse("error", {"message": "Image is too large. Use an image under 8 MB."})
                    return
                contents = [
                    final_prompt,
                    types.Part.from_bytes(data=image_bytes, mime_type=request_data.image_mime_type)
                ]

            last_error = None
            for idx, candidate_model in enumerate(models_to_try):
                sent_any_chunk = False
                try:
                    response = client.models.generate_content_stream(
                        model=candidate_model,
                        contents=contents,
                    )
                    for chunk in response:
                        if chunk.text:
                            sent_any_chunk = True
                            yield sse("chunk", {"text": chunk.text})
                    if candidate_model != model_name:
                        print(f"[fallback] '{model_name}' busy; answered with '{candidate_model}'")
                    yield sse("done", {})
                    return
                except errors.APIError as e:
                    last_error = e
                    code = getattr(e, "code", None)
                    if not sent_any_chunk and code in RETRYABLE_CODES:
                        print(f"[fallback] '{candidate_model}' returned HTTP {code}; trying next model...")
                        if idx < len(models_to_try) - 1:
                            time.sleep(1.0)
                        continue
                    yield sse("error", {"message": f"Model '{candidate_model}' failed: {e}"})
                    return

            yield sse("error", {"message": f"All free-tier models are temporarily busy ({last_error}). Please try again in a moment."})
        except Exception as e:
            yield sse("error", {"message": str(e)})

    return StreamingResponse(generate_stream(), media_type="text/event-stream")