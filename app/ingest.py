import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=180,
    separators=["\n\n", "\n", ". ", " ", ""],
)

OCRCallback = Callable[[bytes, int], str]


@dataclass
class ChunkItem:
    text: str
    page: int
    element_type: str  # "text" | "table" | "ocr_page" | "note"
    chunk_index: int
    source: str


@dataclass
class IngestResult:
    chunks: list[ChunkItem] = field(default_factory=list)
    page_count: int = 0
    table_count: int = 0
    ocr_pages: list[int] = field(default_factory=list)


def compute_file_hash(file_path: str | Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _split_markdown_table(table_md: str, max_chars: int = 1800) -> list[str]:
    """Split oversized Markdown tables by row while repeating the header."""
    cleaned = table_md.strip()
    if len(cleaned) <= max_chars:
        return [cleaned]

    lines = [line for line in cleaned.splitlines() if line.strip()]
    if len(lines) <= 2:
        return text_splitter.split_text(cleaned)

    header = lines[:2]
    data_rows = lines[2:]
    header_block = "\n".join(header)

    parts: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_block)

    for row in data_rows:
        if current_rows and current_len + len(row) + 1 > max_chars:
            parts.append("\n".join(header + current_rows))
            current_rows = []
            current_len = len(header_block)
        current_rows.append(row)
        current_len += len(row) + 1

    if current_rows:
        parts.append("\n".join(header + current_rows))
    return parts


def extract_pdf(
    file_path: str | Path,
    source_name: str,
    ocr_callback: OCRCallback | None = None,
    max_ocr_pages: int = 5,
) -> IngestResult:
    """Extract text chunks, Markdown tables, and optional Vision OCR for scanned pages."""
    result = IngestResult()
    chunk_idx = 0

    with pymupdf.open(str(file_path)) as doc:
        result.page_count = len(doc)

        for page_i in range(len(doc)):
            page = doc[page_i]
            page_num = page_i + 1

            # 1. Extract tables cleanly as header-preserving Markdown chunks
            try:
                finder = page.find_tables()
                found_tables = getattr(finder, "tables", None) or list(finder)
            except Exception:
                found_tables = []

            for table in found_tables:
                try:
                    rows = table.extract()
                    if not rows:
                        continue
                    table_md = table.to_markdown()
                    if not table_md or not table_md.strip():
                        continue
                except Exception:
                    continue

                result.table_count += 1
                for part in _split_markdown_table(table_md):
                    result.chunks.append(
                        ChunkItem(
                            text=part,
                            page=page_num,
                            element_type="table",
                            chunk_index=chunk_idx,
                            source=source_name,
                        )
                    )
                    chunk_idx += 1

            # 2. Extract page text (sorted reading order)
            raw_text = (page.get_text("text", sort=True) or "").strip()
            if len(raw_text) >= 40:
                for piece in text_splitter.split_text(raw_text):
                    if piece.strip():
                        result.chunks.append(
                            ChunkItem(
                                text=piece.strip(),
                                page=page_num,
                                element_type="text",
                                chunk_index=chunk_idx,
                                source=source_name,
                            )
                        )
                        chunk_idx += 1
            elif ocr_callback and len(result.ocr_pages) < max_ocr_pages:
                # 3. Sparse/scanned page: optional multimodal OCR hook via Gemini Vision
                has_visual = bool(page.get_images() or page.get_drawings())
                if has_visual:
                    try:
                        pixmap = page.get_pixmap(dpi=150)
                        png_bytes = pixmap.tobytes("png")
                        ocr_text = (ocr_callback(png_bytes, page_num) or "").strip()
                        if ocr_text:
                            result.ocr_pages.append(page_num)
                            for piece in text_splitter.split_text(ocr_text):
                                if piece.strip():
                                    result.chunks.append(
                                        ChunkItem(
                                            text=piece.strip(),
                                            page=page_num,
                                            element_type="ocr_page",
                                            chunk_index=chunk_idx,
                                            source=source_name,
                                        )
                                    )
                                    chunk_idx += 1
                    except Exception:
                        pass

    return result


def chunk_plain_text(
    text: str,
    source_name: str = "Quick note",
    element_type: str = "note",
) -> list[ChunkItem]:
    if not text or not text.strip():
        return []
    pieces = text_splitter.split_text(text.strip())
    return [
        ChunkItem(
            text=piece.strip(),
            page=1,
            element_type=element_type,
            chunk_index=idx,
            source=source_name,
        )
        for idx, piece in enumerate(pieces)
        if piece.strip()
    ]


def render_pdf_page_png(file_path: str | Path, page_num: int, dpi: int = 140) -> bytes:
    """Render a 1-indexed PDF page to PNG bytes for the visual evidence viewer."""
    with pymupdf.open(str(file_path)) as doc:
        if page_num < 1 or page_num > len(doc):
            raise IndexError(f"Page {page_num} out of range (1-{len(doc)}).")
        page = doc[page_num - 1]
        pixmap = page.get_pixmap(dpi=dpi)
        return pixmap.tobytes("png")