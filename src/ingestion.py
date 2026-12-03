"""Document loading and overlapping chunking utilities."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF


@dataclass(frozen=True)
class DocumentChunk:
    """A single text chunk with source metadata for citation grounding."""

    chunk_id: str
    text: str
    doc_name: str
    page_number: int
    chunk_index: int
    source_type: str = "pdf"
    year: str = ""

    def to_metadata(self) -> dict[str, str | int]:
        """Convert chunk metadata into Chroma-compatible key-value pairs."""
        return {
            "doc_name": self.doc_name,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "source_type": self.source_type,
            "year": self.year,
        }


def clean_whitespace(text: str) -> str:
    """Collapse excessive whitespace while keeping readable spacing."""
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(
    text: str,
    chunk_size_words: int = 350,
    overlap_words: int = 50,
) -> list[str]:
    """Split text into overlapping word windows."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be >= 0 and < chunk_size_words")

    words = clean_whitespace(text).split()
    if not words:
        return []

    step = chunk_size_words - overlap_words
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size_words]
        chunks.append(" ".join(window))
        if start + chunk_size_words >= len(words):
            break
    return chunks


def _make_chunk_id(doc_name: str, page_number: int, chunk_index: int, text: str) -> str:
    digest = hashlib.sha1(f"{doc_name}:{page_number}:{chunk_index}:{text[:80]}".encode("utf-8")).hexdigest()[:12]
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", doc_name).strip("_")[:40]
    return f"{safe_name}_p{page_number}_c{chunk_index}_{digest}"


def _extract_year_hint(text: str) -> str:
    match = re.search(r"\b(19\d{2}|20[0-3]\d)\b", text[:1500])
    return match.group(1) if match else ""


def load_pdf(
    file_path: Path,
    chunk_size_words: int = 350,
    overlap_words: int = 50,
) -> list[DocumentChunk]:
    """Extract text page-by-page from a PDF and return overlapping chunks."""
    path = Path(file_path)
    doc_name = path.name
    chunks: list[DocumentChunk] = []
    year_hint = ""

    with fitz.open(path) as pdf:
        for page_idx, page in enumerate(pdf, start=1):
            page_text = page.get_text("text") or ""
            if page_idx == 1:
                year_hint = _extract_year_hint(page_text)
            for idx, piece in enumerate(chunk_text(page_text, chunk_size_words, overlap_words)):
                chunks.append(
                    DocumentChunk(
                        chunk_id=_make_chunk_id(doc_name, page_idx, idx, piece),
                        text=piece,
                        doc_name=doc_name,
                        page_number=page_idx,
                        chunk_index=idx,
                        source_type="pdf",
                        year=year_hint,
                    )
                )
    return chunks


def load_text_file(
    file_path: Path,
    chunk_size_words: int = 350,
    overlap_words: int = 50,
) -> list[DocumentChunk]:
    """Load a Markdown or plain-text document into overlapping chunks."""
    path = Path(file_path)
    doc_name = path.name
    content = path.read_text(encoding="utf-8")
    year_hint = _extract_year_hint(content)
    source_type = path.suffix.lstrip(".").lower() or "txt"

    chunks: list[DocumentChunk] = []
    for idx, piece in enumerate(chunk_text(content, chunk_size_words, overlap_words)):
        chunks.append(
            DocumentChunk(
                chunk_id=_make_chunk_id(doc_name, 1, idx, piece),
                text=piece,
                doc_name=doc_name,
                page_number=1,
                chunk_index=idx,
                source_type=source_type,
                year=year_hint,
            )
        )
    return chunks


def ingest_file(
    file_path: Path,
    chunk_size_words: int = 350,
    overlap_words: int = 50,
) -> list[DocumentChunk]:
    """Load a supported document (.pdf, .md, .txt) into chunks."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path, chunk_size_words, overlap_words)
    if suffix in {".md", ".txt"}:
        return load_text_file(path, chunk_size_words, overlap_words)
    raise ValueError(f"Unsupported file format: {suffix}. Supported: .pdf, .md, .txt")
