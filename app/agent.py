import ast
import json
import math
import operator
import time
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Generator

import pymupdf
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from app import db
from app.rag import UPLOADS_DIR, retrieve_hybrid

MAX_AGENT_STEPS = 5
MAX_EXPR_LENGTH = 200
MAX_PAGE_CHARS = 4500

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}
_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
}


def _eval_ast_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are allowed.")
        return float(node.value) if isinstance(node.value, float) else int(node.value)

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unsupported identifier: {node.id}")

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        operand = _eval_ast_node(node.operand)
        if not isinstance(operand, (int, float)):
            raise ValueError("Unary operator requires a number.")
        return _UNARY_OPS[type(node.op)](operand)

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            raise ValueError("Binary operator requires numbers.")
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000 or (abs(left) > 1e12 and right > 1):
                raise ValueError("Exponent exceeds safe limit.")
        result = _BINARY_OPS[type(node.op)](left, right)
        if isinstance(result, complex) or not math.isfinite(float(result)):
            raise ValueError("Result is not a finite real number.")
        return result

    if isinstance(node, (ast.List, ast.Tuple)):
        if len(node.elts) > 50:
            raise ValueError("Sequence too long (max 50 items).")
        vals = [_eval_ast_node(e) for e in node.elts]
        if not all(isinstance(v, (int, float)) for v in vals):
            raise ValueError("Sequences must contain only numbers.")
        return vals

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id
        if fname not in _SAFE_FUNCS:
            raise ValueError(f"Function '{fname}' is not allowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")
        args = [_eval_ast_node(a) for a in node.args]
        if fname == "pow":
            if len(args) != 2 or not all(isinstance(a, (int, float)) for a in args):
                raise ValueError("pow expects exactly 2 numeric arguments.")
            if abs(args[1]) > 1000 or (abs(args[0]) > 1e12 and args[1] > 1):
                raise ValueError("Exponent exceeds safe limit.")
        elif fname == "sum":
            if len(args) not in (1, 2) or not isinstance(args[0], list):
                raise ValueError("sum expects a list like sum([1, 2, 3]).")
        result = _SAFE_FUNCS[fname](*args)
        if isinstance(result, complex) or not math.isfinite(float(result)):
            raise ValueError("Result is not a finite real number.")
        return result

    raise ValueError(f"Unsupported syntax: {type(node).__name__}")


def safe_eval_math(expression: str) -> dict[str, Any]:
    """Safely evaluate arithmetic/scientific math expressions via AST (no eval)."""
    cleaned = (expression or "").strip()
    if not cleaned:
        return {"error": "Expression is empty."}
    if len(cleaned) > MAX_EXPR_LENGTH:
        return {"error": f"Expression too long (max {MAX_EXPR_LENGTH} chars)."}
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_ast_node(tree)
        if isinstance(value, float):
            rounded = round(value, 6)
            if rounded.is_integer():
                value = int(rounded)
            else:
                value = rounded
        return {"expression": cleaned, "result": value}
    except ZeroDivisionError:
        return {"error": "Division by zero."}
    except Exception as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Structured-JSON Grounding Verification
# ---------------------------------------------------------------------------
class GroundingVerdict(str, Enum):
    GROUNDED = "grounded"
    PARTIALLY_GROUNDED = "partially_grounded"
    UNSUPPORTED = "unsupported"
    NOT_APPLICABLE = "not_applicable"


class GroundingReport(BaseModel):
    verdict: GroundingVerdict = Field(
        description=(
            "grounded if all document-based claims match the evidence; "
            "partially_grounded if most match but some are missing/imprecise; "
            "unsupported if key claims contradict or aren't backed by evidence; "
            "not_applicable if the answer is general knowledge/coding unrelated to the documents."
        )
    )
    score: int = Field(
        ge=0,
        le=100,
        description="Estimated grounding score from 0 to 100.",
    )
    supported_claims: int = Field(
        ge=0,
        description="Count of concrete factual claims verified against the evidence or tool outputs.",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Up to 5 short claims from the answer not supported by the evidence (empty if grounded or not_applicable).",
    )
    summary: str = Field(
        description="One concise sentence explaining the verification verdict."
    )


def verify_grounding(
    client: genai.Client,
    question: str,
    answer: str,
    citations: list[dict[str, Any]],
    tool_outputs: list[dict[str, Any]] | None = None,
    model_order: list[str] | None = None,
    retryable_codes: set[int] | None = None,
) -> dict[str, Any]:
    """Audit the assistant's answer against retrieved excerpts and calculator outputs."""
    if not answer.strip() or not citations:
        return {
            "verdict": "not_applicable",
            "score": None,
            "supported_claims": 0,
            "unsupported_claims": [],
            "summary": "No document excerpts were retrieved for this answer.",
            "model_used": None,
        }

    evidence_blocks = []
    for c in citations[:12]:
        evidence_blocks.append(
            f"[{c['citation_id']}] ({c['source']}, page {c['page']}, {c['element_type']})\n"
            f"{c['text'][:1400]}"
        )

    calc_blocks = []
    for item in (tool_outputs or []):
        if item.get("tool") == "calculate" and "result" in (item.get("output") or {}):
            out = item["output"]
            calc_blocks.append(f"[TOOL calculate] {out.get('expression')} = {out.get('result')}")

    evidence_text = "\n\n".join(evidence_blocks)
    if calc_blocks:
        evidence_text += "\n\nVerified Calculator Outputs:\n" + "\n".join(calc_blocks)

    verifier_prompt = (
        "You are a strict RAG faithfulness auditor. Compare the Assistant Answer ONLY "
        "against the Evidence Excerpts and Verified Calculator Outputs below.\n\n"
        f"User Question:\n{question}\n\n"
        f"Evidence Excerpts:\n{evidence_text}\n\n"
        f"Assistant Answer:\n{answer[:3500]}\n\n"
        "Rules:\n"
        "- If the question and answer are clearly unrelated to the excerpts (e.g., general coding "
        "or brainstorming with no [S#] citations), return verdict='not_applicable', score=100, "
        "supported_claims=0, unsupported_claims=[].\n"
        "- Otherwise, treat arithmetic derivations confirmed by Verified Calculator Outputs (or simple "
        "correct sums/percentages of cited numbers) as supported.\n"
        "- Flag any invented dates, names, numbers, or claims not backed by the excerpts in unsupported_claims."
    )

    candidates = model_order or ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash"]
    retry_codes = retryable_codes or {429, 500, 503, 504}
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=GroundingReport,
    )

    for idx, model_id in enumerate(candidates):
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=verifier_prompt,
                config=config,
            )
            raw = (resp.text or "").strip()
            if not raw:
                continue
            try:
                parsed = GroundingReport.model_validate_json(raw)
                report = parsed.model_dump(mode="json")
            except Exception:
                data = json.loads(raw)
                report = {
                    "verdict": str(data.get("verdict", "partially_grounded")),
                    "score": int(data.get("score", 50)),
                    "supported_claims": int(data.get("supported_claims", 0)),
                    "unsupported_claims": list(data.get("unsupported_claims", []))[:5],
                    "summary": str(data.get("summary", ""))[:240],
                }
            if report["verdict"] not in {v.value for v in GroundingVerdict}:
                report["verdict"] = "partially_grounded"
            report["score"] = max(0, min(100, int(report.get("score", 0))))
            report["unsupported_claims"] = [str(u)[:180] for u in (report.get("unsupported_claims") or [])[:5]]
            report["model_used"] = model_id
            return report
        except errors.APIError as exc:
            if getattr(exc, "code", None) in retry_codes and idx < len(candidates) - 1:
                time.sleep(0.4)
                continue
            break
        except Exception:
            continue

    return {
        "verdict": "unavailable",
        "score": None,
        "supported_claims": 0,
        "unsupported_claims": [],
        "summary": "Grounding verification skipped because helper models were temporarily busy.",
        "model_used": None,
    }


# ---------------------------------------------------------------------------
# Tool Declarations & Agent Execution Loop
# ---------------------------------------------------------------------------
def _build_agent_tool() -> types.Tool:
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="list_documents",
                description=(
                    "List all PDF documents and saved text notes indexed in the current chat, "
                    "including doc_id, filename, page_count, table_count, chunk_count, and ocr_pages."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={},
                ),
            ),
            types.FunctionDeclaration(
                name="search_documents",
                description=(
                    "Run hybrid retrieval (Dense semantic + BM25 lexical + RRF fusion + FlashRank reranking) "
                    "over documents in this chat. Returns excerpts labeled with citation IDs like S1, S2. "
                    "Call multiple times with focused queries when answering multi-part or comparison questions."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="Focused search query preserving exact terms, IDs, codes, or topic names.",
                        ),
                        "doc_id": types.Schema(
                            type=types.Type.STRING,
                            description="Optional doc_id from list_documents to restrict search to one document.",
                        ),
                        "top_k": types.Schema(
                            type=types.Type.INTEGER,
                            description="Number of chunks to return (1 to 8, default 4).",
                        ),
                    },
                    required=["query"],
                ),
            ),
            types.FunctionDeclaration(
                name="get_document_page_text",
                description=(
                    "Read the complete text of one specific 1-indexed PDF page when chunk search "
                    "misses context or you need to inspect an entire table, list, or specification block."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "doc_id": types.Schema(
                            type=types.Type.STRING,
                            description="The doc_id of the PDF from list_documents or search_documents.",
                        ),
                        "page_num": types.Schema(
                            type=types.Type.INTEGER,
                            description="1-indexed page number to read.",
                        ),
                    },
                    required=["doc_id", "page_num"],
                ),
            ),
            types.FunctionDeclaration(
                name="calculate",
                description=(
                    "Safely evaluate exact arithmetic or engineering math expressions (no text or variables). "
                    "Supports +, -, *, /, //, %, **, pi, e, sqrt, log, log10, log2, exp, sin, cos, tan, "
                    "abs, round, floor, ceil, min, max, sum([a, b, ...]), pow(a, b). "
                    "Use this whenever computing sums, percentages, ratios, or formulas from document numbers."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "expression": types.Schema(
                            type=types.Type.STRING,
                            description="Valid math expression, e.g. '100 * (70 + 30) / 150' or 'sum([2, 12, 7, 4, 12, 8])'.",
                        ),
                    },
                    required=["expression"],
                ),
            ),
        ]
    )


def _make_function_response_part(fc: Any, payload: dict[str, Any]) -> types.Part:
    fc_id = getattr(fc, "id", None)
    if fc_id:
        try:
            return types.Part.from_function_response(
                name=fc.name,
                response=payload,
                id=fc_id,
            )
        except TypeError:
            pass
    return types.Part.from_function_response(
        name=fc.name,
        response=payload,
    )


class _AgentToolbox:
    def __init__(
        self,
        chat_id: str,
        retrieval_mode: str,
        default_top_k: int,
        pinned_doc_filter: str | None,
    ):
        self.chat_id = chat_id
        self.retrieval_mode = retrieval_mode
        self.default_top_k = default_top_k
        self.pinned_doc_filter = pinned_doc_filter

        docs = db.list_documents(chat_id)
        self.doc_page_counts = {
            d["id"]: int(d.get("page_count", 0))
            for d in docs
            if d.get("doc_type") == "pdf"
        }
        self.citations: list[dict[str, Any]] = []
        self._chunk_to_cit: dict[str, str] = {}
        self.tool_outputs: list[dict[str, Any]] = []
        self.retrieval_stats = {
            "mode": retrieval_mode,
            "reranked": False,
            "total_chunks_in_chat": 0,
            "dense_candidates": 0,
            "bm25_candidates": 0,
            "fused_candidates": 0,
            "returned_chunks": 0,
            "latency_ms": 0.0,
            "timings_ms": {"dense_ms": 0.0, "bm25_rrf_ms": 0.0, "rerank_ms": 0.0},
            "doc_filter": pinned_doc_filter,
        }

    def _register_chunk(self, chunk: dict[str, Any]) -> str:
        cid_key = chunk["chunk_id"]
        if cid_key in self._chunk_to_cit:
            return self._chunk_to_cit[cid_key]

        label = f"S{len(self.citations) + 1}"
        self._chunk_to_cit[cid_key] = label
        doc_id = chunk.get("doc_id", "")
        self.citations.append(
            {
                "citation_id": label,
                "doc_id": doc_id,
                "source": chunk.get("source", "document"),
                "page": int(chunk.get("page", 1)),
                "total_pages": self.doc_page_counts.get(doc_id, 0),
                "element_type": chunk.get("element_type", "text"),
                "text": str(chunk.get("text", ""))[:2200],
                "dense_rank": chunk.get("dense_rank"),
                "dense_score": chunk.get("dense_score"),
                "bm25_rank": chunk.get("bm25_rank"),
                "bm25_score": chunk.get("bm25_score"),
                "rrf_score": chunk.get("rrf_score"),
                "rerank_score": chunk.get("rerank_score"),
                "can_preview_page": (
                    doc_id in self.doc_page_counts
                    and chunk.get("element_type") != "note"
                ),
            }
        )
        self.retrieval_stats["returned_chunks"] = len(self.citations)
        return label

    def _list_documents(self) -> tuple[dict[str, Any], str]:
        docs = db.list_documents(self.chat_id)
        if self.pinned_doc_filter:
            docs = [d for d in docs if d["id"] == self.pinned_doc_filter]
        simplified = [
            {
                "doc_id": d["id"],
                "filename": d["filename"],
                "doc_type": d["doc_type"],
                "page_count": d.get("page_count", 0),
                "table_count": d.get("table_count", 0),
                "chunk_count": d.get("chunk_count", 0),
                "ocr_pages": d.get("ocr_pages", []),
            }
            for d in docs
        ]
        summary = f"Found {len(simplified)} document(s)."
        return {"documents": simplified}, summary

    def _search_documents(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"error": "query parameter is required."}, "Missing query"

        try:
            top_k = max(1, min(8, int(args.get("top_k", self.default_top_k))))
        except Exception:
            top_k = self.default_top_k

        doc_filter = self.pinned_doc_filter or (
            str(args["doc_id"]).strip() if args.get("doc_id") else None
        )
        ret = retrieve_hybrid(
            query=query,
            chat_id=self.chat_id,
            final_k=top_k,
            mode=self.retrieval_mode,
            doc_id_filter=doc_filter,
        )
        t = ret["trace"]
        self.retrieval_stats["reranked"] = self.retrieval_stats["reranked"] or bool(t.get("reranked"))
        self.retrieval_stats["total_chunks_in_chat"] = max(
            self.retrieval_stats["total_chunks_in_chat"],
            int(t.get("total_chunks_in_chat", 0)),
        )
        self.retrieval_stats["dense_candidates"] += int(t.get("dense_candidates", 0))
        self.retrieval_stats["bm25_candidates"] += int(t.get("bm25_candidates", 0))
        self.retrieval_stats["fused_candidates"] += int(t.get("fused_candidates", 0))
        self.retrieval_stats["latency_ms"] = round(
            self.retrieval_stats["latency_ms"] + float(t.get("latency_ms", 0.0)), 1
        )
        for tk in ("dense_ms", "bm25_rrf_ms", "rerank_ms"):
            self.retrieval_stats["timings_ms"][tk] = round(
                self.retrieval_stats["timings_ms"][tk]
                + float((t.get("timings_ms") or {}).get(tk, 0.0)),
                1,
            )

        hits = []
        for chunk in ret["chunks"]:
            cit_id = self._register_chunk(chunk)
            hits.append(
                {
                    "citation_id": cit_id,
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "element_type": chunk["element_type"],
                    "doc_id": chunk["doc_id"],
                    "rerank_score": chunk.get("rerank_score"),
                    "rrf_score": chunk.get("rrf_score"),
                    "excerpt": chunk["text"][:1400],
                }
            )
        summary = (
            f"{len(hits)} excerpt(s) [{', '.join(h['citation_id'] for h in hits)}] · {t.get('latency_ms', 0)} ms"
            if hits
            else "No matching excerpts."
        )
        return {"query": query, "results": hits}, summary

    def _get_document_page_text(self, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        doc_id = str(args.get("doc_id") or "").strip()
        if self.pinned_doc_filter and doc_id != self.pinned_doc_filter:
            return {"error": "Document is outside the active document filter."}, "Blocked by filter"
        try:
            page_num = int(args.get("page_num", 0))
        except Exception:
            return {"error": "page_num must be an integer."}, "Invalid page"

        doc = db.get_document(self.chat_id, doc_id)
        if not doc or doc.get("doc_type") != "pdf" or not doc.get("stored_path"):
            return {"error": f"PDF doc_id '{doc_id}' not found in this chat."}, "PDF not found"

        pdf_path = Path(doc["stored_path"]).resolve()
        if UPLOADS_DIR.resolve() not in pdf_path.parents or not pdf_path.is_file():
            return {"error": "Stored PDF file is unavailable."}, "File unavailable"

        with pymupdf.open(str(pdf_path)) as pdf:
            if page_num < 1 or page_num > len(pdf):
                return {"error": f"page_num must be between 1 and {len(pdf)}."}, "Page out of range"
            page = pdf[page_num - 1]
            text = (page.get_text("text", sort=True) or "").strip()

        clipped = text[:MAX_PAGE_CHARS]
        cit_id = self._register_chunk(
            {
                "chunk_id": f"fullpage_{doc_id}_{page_num}",
                "doc_id": doc_id,
                "source": doc["filename"],
                "page": page_num,
                "element_type": "page",
                "text": clipped,
                "dense_rank": None,
                "dense_score": None,
                "bm25_rank": None,
                "bm25_score": None,
                "rrf_score": None,
                "rerank_score": None,
            }
        )
        summary = f"Read {doc['filename']} p.{page_num} → [{cit_id}] ({len(clipped)} chars)"
        return {
            "citation_id": cit_id,
            "source": doc["filename"],
            "page": page_num,
            "truncated": len(text) > MAX_PAGE_CHARS,
            "text": clipped,
        }, summary

    def execute(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], str]:
        try:
            if name == "list_documents":
                out, summary = self._list_documents()
            elif name == "search_documents":
                out, summary = self._search_documents(args)
            elif name == "get_document_page_text":
                out, summary = self._get_document_page_text(args)
            elif name == "calculate":
                out = safe_eval_math(str(args.get("expression") or ""))
                summary = (
                    f"= {out['result']}"
                    if "result" in out
                    else f"Error: {out.get('error', 'invalid')}"
                )
            else:
                out = {"error": f"Unknown tool: {name}"}
                summary = f"Unknown tool: {name}"
        except Exception as exc:
            out = {"error": str(exc)}
            summary = f"Tool error: {exc}"

        self.tool_outputs.append({"tool": name, "args": args, "output": out})
        return out, summary


def run_agent_stream(
    client: genai.Client,
    chat_id: str,
    initial_contents: list[types.Content],
    models_to_try: list[str],
    retrieval_mode: str,
    top_k: int,
    doc_id_filter: str | None,
    system_instruction: str,
    retryable_codes: set[int],
    max_steps: int = MAX_AGENT_STEPS,
) -> Generator[tuple[str, dict[str, Any]], None, None]:
    """
    Execute a multi-step Gemini tool-calling loop with live SSE event yields.
    Yields tuples of (event_type, payload):
      - ('agent_step', {...})
      - ('meta', {'chat_id', 'citations', 'trace'})
      - ('chunk', {'text'})
      - ('final_ready', {'text', 'citations', 'trace', 'model_used', 'tool_outputs'})
      - ('error', {'message'})
    """
    tool_def = _build_agent_tool()
    agent_system = (
        f"{system_instruction}\n\n"
        "AGENT RESEARCH MODE INSTRUCTIONS:\n"
        "- You have tools: list_documents, search_documents, get_document_page_text, and calculate.\n"
        "- For any question about uploaded files, inspect documents with search_documents "
        "(calling it multiple times with targeted queries for multi-part comparisons, or "
        "get_document_page_text for full tables/lists). Use list_documents first if unsure which files exist.\n"
        "- Whenever computing sums, percentages, differences, ratios, or formulas from document "
        "values (or standalone math questions), call calculate to verify exact numbers.\n"
        "- Cite every factual claim taken from tool excerpts inline using exact bracket tags "
        "like [S1], [S2] matching the citation_id returned by search_documents or get_document_page_text. "
        "Do not invent citation IDs. Format formulas clearly with LaTeX ($...$ or $$...$$).\n"
        "- If the user asks a general question unrelated to uploaded documents, answer directly without "
        "forced document citations."
    )
    tool_config = types.GenerateContentConfig(
        system_instruction=agent_system,
        tools=[tool_def],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    synth_config = types.GenerateContentConfig(system_instruction=agent_system)

    last_error: Any = None
    for model_idx, candidate_model in enumerate(models_to_try):
        toolbox = _AgentToolbox(
            chat_id=chat_id,
            retrieval_mode=retrieval_mode,
            default_top_k=top_k,
            pinned_doc_filter=doc_id_filter,
        )
        loop_contents: list[types.Content] = list(initial_contents)
        agent_steps: list[dict[str, Any]] = []
        sent_any_chunk = False
        restarted_for_fallback = False

        try:
            for step_num in range(1, max_steps + 1):
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=loop_contents,
                    config=tool_config,
                )
                candidates = getattr(response, "candidates", None) or []
                if not candidates or not getattr(candidates[0], "content", None):
                    raise RuntimeError("Model returned an empty response.")

                model_content = candidates[0].content
                parts = list(getattr(model_content, "parts", None) or [])
                fc_parts = [
                    p.function_call for p in parts if getattr(p, "function_call", None)
                ]

                if not fc_parts:
                    text_parts = [
                        p.text
                        for p in parts
                        if getattr(p, "text", None) and not getattr(p, "thought", False)
                    ]
                    final_text = "".join(text_parts).strip()
                    trace = {
                        **toolbox.retrieval_stats,
                        "agent_mode": True,
                        "agent_steps": agent_steps,
                    }
                    yield (
                        "meta",
                        {
                            "chat_id": chat_id,
                            "citations": toolbox.citations,
                            "trace": trace,
                        },
                    )
                    if final_text:
                        sent_any_chunk = True
                        yield ("chunk", {"text": final_text})
                    yield (
                        "final_ready",
                        {
                            "text": final_text,
                            "citations": toolbox.citations,
                            "trace": trace,
                            "model_used": candidate_model,
                            "tool_outputs": toolbox.tool_outputs,
                        },
                    )
                    return

                # Preserve exact model Content object so Gemini thought_signature stays intact
                loop_contents.append(model_content)

                fr_parts: list[types.Part] = []
                for fc_idx, fc in enumerate(fc_parts):
                    call_id = f"step_{step_num}_{fc_idx}"
                    args = dict(getattr(fc, "args", None) or {})
                    running_event = {
                        "call_id": call_id,
                        "step": step_num,
                        "tool": fc.name,
                        "args": args,
                        "status": "running",
                        "summary": "",
                        "duration_ms": None,
                    }
                    yield ("agent_step", running_event)

                    t0 = time.perf_counter()
                    result_payload, summary = toolbox.execute(fc.name, args)
                    duration_ms = round((time.perf_counter() - t0) * 1000, 1)

                    done_event = {
                        "call_id": call_id,
                        "step": step_num,
                        "tool": fc.name,
                        "args": args,
                        "status": "error" if "error" in result_payload else "done",
                        "summary": summary,
                        "duration_ms": duration_ms,
                    }
                    agent_steps.append(done_event)
                    yield ("agent_step", done_event)
                    fr_parts.append(_make_function_response_part(fc, result_payload))

                loop_contents.append(types.Content(role="user", parts=fr_parts))

                # Update live Evidence drawer + source pills as new chunks arrive
                trace = {
                    **toolbox.retrieval_stats,
                    "agent_mode": True,
                    "agent_steps": agent_steps,
                }
                yield (
                    "meta",
                    {
                        "chat_id": chat_id,
                        "citations": toolbox.citations,
                        "trace": trace,
                    },
                )

            # Max tool rounds reached: synthesize final answer cleanly without tools
            loop_contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "You have reached the tool step limit. Synthesize a complete, "
                                "clear final answer now using only the tool results gathered above, "
                                "citing excerpts inline with [S1], [S2], etc."
                            )
                        )
                    ],
                )
            )
            chunks_acc: list[str] = []
            stream_resp = client.models.generate_content_stream(
                model=candidate_model,
                contents=loop_contents,
                config=synth_config,
            )
            for chunk in stream_resp:
                if chunk.text:
                    sent_any_chunk = True
                    chunks_acc.append(chunk.text)
                    yield ("chunk", {"text": chunk.text})

            trace = {
                **toolbox.retrieval_stats,
                "agent_mode": True,
                "agent_steps": agent_steps,
            }
            yield (
                "final_ready",
                {
                    "text": "".join(chunks_acc),
                    "citations": toolbox.citations,
                    "trace": trace,
                    "model_used": candidate_model,
                    "tool_outputs": toolbox.tool_outputs,
                },
            )
            return

        except errors.APIError as exc:
            last_error = exc
            code = getattr(exc, "code", None)
            if not sent_any_chunk and code in retryable_codes and model_idx < len(models_to_try) - 1:
                print(f"[agent fallback] '{candidate_model}' returned HTTP {code}; switching model...")
                restarted_for_fallback = True
                time.sleep(0.8)
            if restarted_for_fallback:
                yield (
                    "agent_step",
                    {
                        "call_id": f"fallback_{model_idx}",
                        "step": 0,
                        "tool": "fallback",
                        "args": {"from": candidate_model, "to": models_to_try[model_idx + 1]},
                        "status": "done",
                        "summary": f"Model busy (HTTP {code}), switched to {models_to_try[model_idx + 1]}",
                        "duration_ms": 0,
                    },
                )
                continue
            yield ("error", {"message": f"Agent model '{candidate_model}' failed: {exc}"})
            return
        except Exception as exc:
            yield ("error", {"message": f"Agent error: {exc}"})
            return

    yield (
        "error",
        {
            "message": (
                f"All free-tier models are temporarily busy ({last_error}). "
                "Please try again shortly."
            )
        },
    )