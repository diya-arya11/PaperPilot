"""Benchmark script comparing Vector, BM25, and Hybrid (RRF) retrieval accuracy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import get_settings
from src.embeddings import DeterministicTestEmbedder, Embedder, GeminiEmbedder
from src.ingestion import ingest_file
from src.retriever import HybridRetriever, SearchMode


def evaluate_retrieval(
    retriever: HybridRetriever,
    eval_items: list[dict],
    mode: SearchMode,
    top_k: int = 3,
) -> dict[str, float]:
    """Measure Hit@K (expected doc + keyword recall) for a retrieval mode."""
    doc_hits = 0
    keyword_hits = 0

    for item in eval_items:
        results = retriever.search(item["question"], top_k=top_k, mode=mode)
        combined_text = " ".join(r.text.lower() for r in results)
        matched_docs = {r.doc_name for r in results}

        if item.get("expected_doc") in matched_docs:
            doc_hits += 1

        expected_kws = [kw.lower() for kw in item.get("expected_keywords", [])]
        if expected_kws and any(kw in combined_text for kw in expected_kws):
            keyword_hits += 1

    total = max(len(eval_items), 1)
    return {
        "doc_hit_rate": round(doc_hits / total, 3),
        "keyword_hit_rate": round(keyword_hits / total, 3),
        "total": float(len(eval_items)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PaperPilot retrieval modes.")
    parser.add_argument("--eval-file", type=Path, default=Path("sample_data/sample_eval.json"))
    parser.add_argument("--docs-dir", type=Path, default=Path("sample_data"))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use offline DeterministicTestEmbedder instead of Gemini API embeddings.",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.offline:
        embedder: Embedder = DeterministicTestEmbedder()
    else:
        if not settings.gemini_api_key:
            raise SystemExit("GEMINI_API_KEY not found. Set it in .env or pass --offline.")
        embedder = GeminiEmbedder(
            api_key=settings.gemini_api_key,
            model=settings.embed_model,
            dimensions=settings.embed_dimensions,
        )

    retriever = HybridRetriever(embedder=embedder, persist_dir=None, collection_name="eval_bench")

    doc_files = [
        p for p in args.docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".txt"}
    ]
    for doc_path in doc_files:
        chunks = ingest_file(
            doc_path,
            chunk_size_words=settings.chunk_size_words,
            overlap_words=settings.chunk_overlap_words,
        )
        retriever.add_chunks(chunks)

    eval_items = json.loads(args.eval_file.read_text(encoding="utf-8"))
    print(f"Indexed {retriever.count()} chunks from {len(doc_files)} file(s).")
    print(f"Evaluating {len(eval_items)} questions (top_k={args.top_k}):\n")

    for mode in ("vector", "bm25", "hybrid"):
        metrics = evaluate_retrieval(retriever, eval_items, mode=mode, top_k=args.top_k)
        print(
            f"Mode={mode:<6} | Doc Hit@{args.top_k}: {metrics['doc_hit_rate']*100:5.1f}% "
            f"| Keyword Hit@{args.top_k}: {metrics['keyword_hit_rate']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
