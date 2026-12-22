# GenAI Agent & RAG Workspace

A Dockerized multimodal chat and Retrieval-Augmented Generation (RAG) web application built with **FastAPI**, **ChromaDB**, **HuggingFace sentence-transformers**, and the **Gemini API** (`google-genai`). Upload PDFs or quick text notes for grounded Q&A, attach images for visual analysis, stream responses in real time over Server-Sent Events (SSE), and handle temporary API spikes with automatic multi-model fallback.

## Features

- **Document & Note RAG:** Upload text-based PDFs (or save quick text notes) to chunk, embed with `all-MiniLM-L6-v2`, and retrieve top matching context (`k=3`) via ChromaDB.
- **Image Analysis:** Attach JPG, PNG, or WebP images (up to 8 MB, validated on both upload and chat) for multimodal Q&A.
- **Real-Time Streaming:** Streams Gemini responses token-by-token over SSE with stop/abort, regenerate, and copy-code actions.
- **Automatic Free-Tier Fallback:** Switches across `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.5-flash-lite`, and `gemini-3.1-flash-lite` on transient HTTP `429`/`500`/`503`/`504` errors before streaming begins.
- **Modern Workspace UI:** Responsive Tailwind interface with Markdown rendering (sanitized via DOMPurify), dark/light mode, local chat history (`localStorage`), drag-and-drop uploads, and 7 guided workspace starter cards (Resume builder, Essay writer, Email assistant, Prompt generator, Health guide, Study coach, Sports analyst).
- **Safe File Handling:** Uses temporary filenames via `tempfile.NamedTemporaryFile` and deletes uploaded PDFs immediately after indexing in a `finally` block.

## Architecture

```text
Browser UI (HTML/JS, Tailwind, Marked, DOMPurify)
   │  SSE stream / JSON / multipart upload
   ▼
FastAPI Backend (app/main.py)
   ├── POST /api/upload   → Validates file → temp PDF → PyPDFLoader → ChromaDB (in-memory)
   ├── POST /api/note     → Text note → RecursiveCharacterTextSplitter → ChromaDB
   ├── POST /api/chat     → Similarity search (top-3) + optional image → Gemini API (auto-fallback)
   └── GET  /             → Serves app/templates/index.html
```

## Tech Stack

- **Backend:** FastAPI, Uvicorn, Pydantic, Python 3.11+
- **LLM & Multimodal API:** `google-genai` (Gemini Free Tier models)
- **RAG Pipeline:** LangChain (`PyPDFLoader`, `RecursiveCharacterTextSplitter`), `langchain-huggingface`, `sentence-transformers` (`all-MiniLM-L6-v2`), ChromaDB
- **Frontend:** Jinja2 templates, Tailwind CSS (CDN), Marked.js, DOMPurify, Font Awesome 6.4.0
- **Packaging:** Docker (`python:3.11-slim`)

## Project Structure

```text
.
├── app/
│   ├── main.py                # FastAPI routes, SSE streaming, image checks, model fallback
│   ├── rag.py                 # PDF/text chunking, embeddings, and ChromaDB retrieval
│   └── templates/
│       └── index.html         # Chat UI, workspace cards, attachment menu, dark/light theme
├── .dockerignore
├── .env.example               # Safe environment variable template
├── .gitignore
├── Dockerfile                 # Container configuration (port 8000)
└── requirements.txt
```

## Getting Started (Local)

1. **Clone the repository and enter the folder:**
   ```bash
   git clone <your-repo-url>
   cd ai-agent-app
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   *(On macOS/Linux: `source venv/bin/activate`)*

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Gemini API key from Google AI Studio:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   # Optional: only needed if downloading gated HuggingFace models
   # HF_TOKEN=your_huggingface_token_here
   ```

5. **Run the server:**
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
   Open `http://127.0.0.1:8000` in your browser.

## Run with Docker

```bash
docker build -t genai-rag-workspace .
docker run -p 8000:8000 --env-file .env genai-rag-workspace
```

Then visit `http://127.0.0.1:8000`.

## Usage Notes & Current Limitations

- Uploaded PDFs and notes are stored in **in-memory per-chat ChromaDB collections** isolated by `chat_id`, so separate chats do not leak documents into each other. Indexed context resets whenever the server restarts; uploading a new PDF in a chat replaces that chat's collection, while saving a text note adds to it.
- Chat history and selected model preferences persist in browser `localStorage`.
- When using Gemini Free Tier API keys, avoid uploading sensitive personal or confidential documents/images.

## Roadmap

- Persistent ChromaDB storage across server restarts and a one-click clear-context endpoint
- Multi-turn conversation memory sent to the Gemini API
- Cloud deployment with lightweight API-based embeddings

## Acknowledgments

Built as part of the AICTE / IBM SkillsBuild Gen AI & Cloud Computing project portfolio.
