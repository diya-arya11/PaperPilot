"""Unit tests for ChromaDB + BM25 hybrid retrieval and filtering."""

from src.embeddings import DeterministicTestEmbedder
from src.ingestion import DocumentChunk
from src.retriever import HybridRetriever


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="c1",
            text="LoRA freezes pretrained weights and trains low-rank matrices B and A.",
            doc_name="lora.pdf",
            page_number=2,
            chunk_index=0,
            year="2021",
        ),
        DocumentChunk(
            chunk_id="c2",
            text="RoPE rotates query and key vectors in 2D subspaces for relative positions.",
            doc_name="rope.pdf",
            page_number=4,
            chunk_index=0,
            year="2021",
        ),
        DocumentChunk(
            chunk_id="c3",
            text="FlashAttention optimizes GPU SRAM IO to speed up exact attention.",
            doc_name="flash.pdf",
            page_number=1,
            chunk_index=0,
            year="2022",
        ),
    ]


def test_hybrid_search_finds_exact_and_semantic_matches() -> None:
    retriever = HybridRetriever(embedder=DeterministicTestEmbedder(), persist_dir=None, collection_name="test_hybrid")
    added = retriever.add_chunks(_sample_chunks())
    assert added == 3
    assert retriever.count() == 3

    for mode in ("vector", "bm25", "hybrid"):
        hits = retriever.search("LoRA low-rank matrices", top_k=2, mode=mode)
        assert hits
        assert hits[0].doc_name == "lora.pdf"


def test_doc_filter_and_delete_document() -> None:
    retriever = HybridRetriever(embedder=DeterministicTestEmbedder(), persist_dir=None, collection_name="test_filter")
    retriever.add_chunks(_sample_chunks())

    filtered = retriever.search("attention weights", top_k=3, mode="hybrid", doc_filter="rope.pdf")
    assert all(hit.doc_name == "rope.pdf" for hit in filtered)

    retriever.delete_document("flash.pdf")
    docs = retriever.list_documents()
    assert "flash.pdf" not in docs
    assert retriever.count() == 2
