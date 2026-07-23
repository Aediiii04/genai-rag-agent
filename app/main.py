import os
import json
import shutil
import base64
import tempfile
from pathlib import Path
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types
from app.rag import process_pdf, process_text, get_context

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"

app = FastAPI()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

ALLOWED_MODELS = {
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash",
    "gemini-3.1-pro",
}
DEFAULT_MODEL = "gemini-3.1-flash-lite"

class QueryRequest(BaseModel):
    prompt: str
    model: str | None = None
    temperature: float | None = None
    image_data: str | None = None
    image_mime_type: str | None = None

class TextNoteRequest(BaseModel):
    text: str
    name: str | None = None

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    file_name = file.filename or "upload"
    is_pdf = file_name.lower().endswith(".pdf")
    image_types = {"image/jpeg", "image/png", "image/webp"}

    if not is_pdf and file.content_type not in image_types:
        raise HTTPException(status_code=400, detail="Upload a PDF, JPG, PNG, or WebP image.")

    if not is_pdf:
        return {"message": "Image ready for analysis", "type": "image", "name": file_name}

    # Keep the uploaded filename out of the filesystem path and always remove
    # the temporary copy, including when PDF parsing fails.
    temp_dir = BASE_DIR.parent / "temp"
    temp_dir.mkdir(exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=temp_dir, suffix=".pdf", delete=False) as buffer:
            temp_path = Path(buffer.name)
            shutil.copyfileobj(file.file, buffer)

        chunks_count = process_pdf(str(temp_path))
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
    chunks_count = process_text(text, note.name or "Quick note")
    return {"message": "Note indexed successfully", "type": "note", "chunks": chunks_count, "name": note.name or "Quick note"}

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
        temperature = request_data.temperature if request_data.temperature is not None else 0.7
        temperature = max(0.0, min(temperature, 2.0))

        retrieved_context = get_context(request_data.prompt)
        if retrieved_context:
            final_prompt = f"Context from uploaded document:\n{retrieved_context}\n\nUser Question: {request_data.prompt}\nAnswer using the context provided."
        else:
            final_prompt = request_data.prompt

        try:
            client = genai.Client(api_key=api_key)
            contents = final_prompt
            if request_data.image_data:
                if request_data.image_mime_type not in {"image/jpeg", "image/png", "image/webp"}:
                    yield sse("error", {"message": "Unsupported image format. Use JPG, PNG, or WebP."})
                    return
                image_bytes = base64.b64decode(request_data.image_data, validate=True)
                if len(image_bytes) > 8 * 1024 * 1024:
                    yield sse("error", {"message": "Image is too large. Use an image under 8 MB."})
                    return
                contents = [final_prompt, types.Part.from_bytes(data=image_bytes, mime_type=request_data.image_mime_type)]
            response = client.models.generate_content_stream(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(temperature=temperature)
            )
            for chunk in response:
                if chunk.text:
                    yield sse("chunk", {"text": chunk.text})
            yield sse("done", {})
        except Exception as e:
            yield sse("error", {"message": str(e)})

    return StreamingResponse(generate_stream(), media_type="text/event-stream")
