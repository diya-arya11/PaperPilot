"""Unit tests for document ingestion and chunking."""

from pathlib import Path

import fitz
import pytest

from src.ingestion import chunk_text, ingest_file


def test_chunk_text_respects_size_and_overlap() -> None:
    words = [f"w{i}" for i in range(100)]
    chunks = chunk_text(" ".join(words), chunk_size_words=40, overlap_words=10)
    assert len(chunks) == 3
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]


def test_chunk_text_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size_words=10, overlap_words=10)


def test_ingest_markdown_and_pdf(tmp_path: Path) -> None:
    md_path = tmp_path / "notes.md"
    md_path.write_text("Transformers (2023) rely on self-attention mechanisms.", encoding="utf-8")
    md_chunks = ingest_file(md_path, chunk_size_words=50, overlap_words=10)
    assert len(md_chunks) == 1
    assert md_chunks[0].doc_name == "notes.md"
    assert md_chunks[0].year == "2023"

    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Page one introduces LoRA rank decomposition in 2021.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Page two compares inference latency across adapters.")
    doc.save(pdf_path)
    doc.close()

    pdf_chunks = ingest_file(pdf_path, chunk_size_words=50, overlap_words=10)
    assert len(pdf_chunks) == 2
    assert [c.page_number for c in pdf_chunks] == [1, 2]
    assert pdf_chunks[0].year == "2021"
