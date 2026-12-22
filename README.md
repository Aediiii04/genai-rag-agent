# GenAI Agent & RAG Workspace v2.1

![CI](https://github.com/Aediiii04/genai-rag-agent/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688.svg)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB%20Persistent-orange.svg)

A persistent, **agentic multimodal RAG workspace** built with **FastAPI, SQLite, ChromaDB, PyMuPDF, Okapi BM25, FlashRank, and the Google Gemini API**. Designed to deliver verifiable document grounding, multi-step tool calling, and measurable retrieval quality beyond basic vector-only PDF chat wrappers.

---

## Architecture

```mermaid
flowchart LR
    U[Browser UI<br/>Marked · DOMPurify · KaTeX] -->|SSE / REST| API[FastAPI Backend<br/>app/main.py]
    API --> ING[Layout-Aware Ingestion<br/>PyMuPDF + Tables + Vision OCR]
    ING --> DB[(SQLite WAL<br/>Chats · Docs · Traces)]
    ING --> VDB[(Persistent ChromaDB<br/>Per-Chat Collections)]
    ING --> BM25[Okapi BM25 Index<br/>Exact Terms & Codes]

    API --> RET[Hybrid Retrieval<br/>Dense + BM25 + RRF k=60]
    VDB --> RET
    BM25 --> RET
    RET --> RR[FlashRank ONNX<br/>Cross-Encoder Reranker]

    API --> AG[Agent Mode Loop<br/>Manual Tool Calling]
    AG --> T1[search_documents]
    AG --> T2[get_document_page_text]
    AG --> T3[list_documents]
    AG --> T4[AST Safe Calculator]
    T1 --> RET

    RR --> LLM[Gemini API<br/>Auto-Fallback 429/5xx]
    AG --> LLM
    LLM --> VER[Structured-JSON<br/>Grounding Audit]
    VER --> U
```

---

## Key Capabilities

- **Layout-Aware Multimodal Ingestion (`app/ingest.py`):** Extracts sorted text, header-preserving Markdown tables via PyMuPDF, SHA-256 deduplication per chat, and optional Gemini Vision OCR for sparse/scanned pages (up to 5 pages/PDF).
- **Hybrid Retrieval + Reranking (`app/rag.py`):** Fuses **Dense semantic search** (`all-MiniLM-L6-v2` + persistent ChromaDB) with **Okapi BM25** lexical search via **Reciprocal Rank Fusion** ($k = 60$), then reranks top candidates using **FlashRank** (`ms-marco-MiniLM-L-12-v2` ONNX on CPU). Switch live between `dense`, `hybrid`, and `hybrid_rerank` in Settings.
- **Persistent Multi-Chat Isolation (`app/db.py`):** Stores chats, messages, citations, traces, and document records in **SQLite (WAL mode)** and isolates vectors in per-`chat_id` hashed ChromaDB collections. Supports per-document filtering, deletion, and survival across server restarts.
- **Evidence, Citations & Page Viewer:** Streams inline clickable **`[S1]`** badges linked to a slide-over **Evidence & Retrieval Trace Drawer** showing Dense/BM25/RRF/Rerank scores, stage timings (ms), full excerpts, and **rendered PNG page previews** (`GET /api/documents/{doc_id}/page/{page_num}`).
- **Agentic Research Mode (`app/agent.py`):** Manual `google-genai` tool-calling loop with live collapsible `agent_step` streaming, preserving Gemini `thought_signature` across turns. Includes `list_documents`, `search_documents`, `get_document_page_text`, and a **sandboxed AST math evaluator** (zero `eval()`).
- **Automated Grounding Verification:** Runs a fast structured-JSON (`response_schema`) Pydantic auditor against retrieved `[S#]` excerpts and `calculate` tool outputs to surface **Grounded / Partial / Unsupported** badges and flag unsupported claims.
- **Resilience & Rendering:** Real-time SSE streaming (stop/regenerate), multi-turn memory with follow-up query rewriting, **automatic multi-model failover** on HTTP `429/500/503/504`, standalone image chat (JPG/PNG/WebP), and DOMPurify-safe **KaTeX math** rendering.

---

## Retrieval Benchmark (`eval/run_eval.py`)

Evaluates `dense` vs. `hybrid` vs. `hybrid_rerank` on the 16-passage / 12-query synthetic benchmark (`eval/dataset.json`, split evenly between exact lexical ID lookups and paraphrased semantic queries).

### Retrieval Benchmark Summary (Overall)

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 1.000 | 1.000 | 1.000 | 1.000 | 147.3 | 602.5 |
| `hybrid` | 0.917 | 1.000 | 1.000 | 0.958 | 44.8 | 69.8 |
| `hybrid_rerank` | 1.000 | 1.000 | 1.000 | 1.000 | 1768.6 | 2590.6 |

### Slice Breakdown (MRR@5)

| Mode | Lexical Queries | Semantic Queries |
| :--- | :---: | :---: |
| `dense` | 1.000 | 1.000 |
| `hybrid` | 1.000 | 0.917 |
| `hybrid_rerank` | 1.000 | 1.000 |

### Per-Query Rank (1 = best, `-` = outside top-5)

| ID | Type | Dense | Hybrid (RRF) | Hybrid + Rerank |
| :--- | :--- | :---: | :---: | :---: |
| L1 | lexical | 1 | 1 | 1 |
| L2 | lexical | 1 | 1 | 1 |
| L3 | lexical | 1 | 1 | 1 |
| L4 | lexical | 1 | 1 | 1 |
| L5 | lexical | 1 | 1 | 1 |
| L6 | lexical | 1 | 1 | 1 |
| S1 | semantic | 1 | 2 | 1 |
| S2 | semantic | 1 | 1 | 1 |
| S3 | semantic | 1 | 1 | 1 |
| S4 | semantic | 1 | 1 | 1 |
| S5 | semantic | 1 | 1 | 1 |
| S6 | semantic | 1 | 1 | 1 |

---

## Quickstart

### 1. Local Setup (Windows PowerShell / macOS / Linux)

```bash
git clone [https://github.com/Aediiii04/genai-rag-agent.git](https://github.com/Aediiii04/genai-rag-agent.git)
cd genai-rag-agent
python -m venv venv
# Windows: .\venv\Scripts\activate   |   macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Start the server:

```bash
uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000`.

### 2. Docker

```bash
docker build -t genai-rag-agent .
docker run --rm -p 8000:8000 --env-file .env genai-rag-agent
```

### 3. Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

---

## Engineering Notes & Design Trade-offs

- **Why `role="user"` for tool responses:** The Gemini Developer API rejects `role="tool"` on `Content` objects (`INVALID_ARGUMENT`); returning `function_response` parts under `role="user"` while preserving the prior `model` `Content` keeps multi-turn `thought_signature` intact.
- **Why IDF clamping on `BM25Okapi`:** On tiny corpora (1–2 chunks), `BM25Okapi` produces negative IDFs that zero out matches when filtered by `sc > 0`. Clamping IDF to a tiny positive floor (`0.01`) fixes single-note retrieval while keeping non-matching documents at `0.0`.
- **Why AST evaluation instead of `eval()`:** Walking `ast.parse(..., mode="eval")` against an explicit operator/function allowlist eliminates arbitrary code execution during Agent math calls.
- **Why lazy model loading:** Deferring `SentenceTransformer` and FlashRank initialization until first retrieval/index keeps FastAPI startup fast and lets the `pytest` CI suite run offline without downloading multi-hundred-MB weights.

---

## Screenshots / Demo

<!-- Drag 2-3 screenshots here on GitHub: (1) Agent Reasoning + [S1] Evidence Drawer, (2) Rendered PDF Page Preview, (3) Grounding Audit + Dark Mode -->

## Project Structure

```text
app/
  db.py               # SQLite WAL persistence (chats, messages, docs, traces)
  ingest.py           # PyMuPDF text/table extraction, OCR hook, page renderer
  rag.py              # Persistent ChromaDB + BM25Okapi + RRF + FlashRank
  agent.py            # Manual tool-calling loop, AST math, grounding verifier
  main.py             # FastAPI REST + SSE streaming endpoints
  templates/
    index.html        # Workspace UI (Tailwind, Marked, DOMPurify, KaTeX)
eval/
  dataset.json        # Synthetic lexical + semantic retrieval benchmark
  run_eval.py         # Hit@K, MRR@5, Avg/P95 latency runner -> results.json
tests/
  test_core.py        # Offline unit & FastAPI TestClient suite
.github/workflows/
  ci.yml              # GitHub Actions CI (Python 3.11, CPU PyTorch, pytest)
```