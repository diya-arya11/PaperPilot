"""Hybrid retriever combining ChromaDB vector search, BM25, and Reciprocal Rank Fusion."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import chromadb
from rank_bm25 import BM25Okapi

from src.embeddings import Embedder
from src.ingestion import DocumentChunk

SearchMode = Literal["hybrid", "vector", "bm25"]


@dataclass(frozen=True)
class RetrievedChunk:
    """A single retrieved passage with relevance score and source metadata."""

    chunk_id: str
    text: str
    doc_name: str
    page_number: int
    score: float
    year: str = ""
    source_type: str = "pdf"

    def citation_label(self) -> str:
        """Return a clean human-readable citation string."""
        if self.source_type == "arxiv":
            return f"[{self.doc_name}]"
        return f"[{self.doc_name}, p. {self.page_number}]"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text.lower())


class HybridRetriever:
    """Stores document chunks in ChromaDB and retrieves via Dense + BM25 RRF."""

    def __init__(
        self,
        embedder: Embedder,
        persist_dir: Path | None = Path("data/chroma_db"),
        collection_name: str = "paperpilot_docs",
    ) -> None:
        self.embedder = embedder
        if persist_dir is None:
            self.client = chromadb.EphemeralClient()
        else:
            persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(persist_dir))

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._records: list[dict] = []
        self._bm25: BM25Okapi | None = None
        self._refresh_bm25_index()

    def _refresh_bm25_index(self) -> None:
        """Load stored documents from ChromaDB to keep the BM25 index in sync."""
        stored = self.collection.get(include=["documents", "metadatas"])
        ids = stored.get("ids") or []
        docs = stored.get("documents") or []
        metas = stored.get("metadatas") or []

        self._records = [
            {
                "id": cid,
                "text": text,
                "metadata": meta or {},
                "tokens": _tokenize(text),
            }
            for cid, text, meta in zip(ids, docs, metas)
        ]
        if self._records:
            self._bm25 = BM25Okapi([r["tokens"] for r in self._records])
        else:
            self._bm25 = None

    def count(self) -> int:
        """Return total number of indexed chunks."""
        return len(self._records)

    def list_documents(self) -> dict[str, int]:
        """Return a mapping of indexed document names to chunk counts."""
        counts = Counter(r["metadata"].get("doc_name", "unknown") for r in self._records)
        return dict(sorted(counts.items()))

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Embed and upsert document chunks into ChromaDB and refresh BM25."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_documents(texts)
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[c.to_metadata() for c in chunks],
        )
        self._refresh_bm25_index()
        return len(chunks)

    def delete_document(self, doc_name: str) -> None:
        """Delete all chunks belonging to a specific document."""
        self.collection.delete(where={"doc_name": doc_name})
        self._refresh_bm25_index()

    def _vector_search(
        self,
        query: str,
        limit: int,
        doc_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        if not self._records:
            return []

        matching_records = (
            [r for r in self._records if r["metadata"].get("doc_name") == doc_filter]
            if doc_filter
            else self._records
        )
        if not matching_records:
            return []

        n_results = min(limit, len(matching_records))
        query_vec = self.embedder.embed_query(query)
        where = {"doc_name": doc_filter} if doc_filter else None

        res = self.collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, distances):
            similarity = max(0.0, 1.0 - float(dist))
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=text,
                    doc_name=str(meta.get("doc_name", "unknown")),
                    page_number=int(meta.get("page_number", 1)),
                    score=similarity,
                    year=str(meta.get("year", "")),
                    source_type=str(meta.get("source_type", "pdf")),
                )
            )
        return results

    def _bm25_search(
        self,
        query: str,
        limit: int,
        doc_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        if not self._bm25 or not self._records:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        scored_items: list[tuple[float, dict]] = []
        for record, score in zip(self._records, scores):
            if doc_filter and record["metadata"].get("doc_name") != doc_filter:
                continue
            if score > 0:
                scored_items.append((float(score), record))

        scored_items.sort(key=lambda item: item[0], reverse=True)
        results: list[RetrievedChunk] = []
        for score, record in scored_items[:limit]:
            meta = record["metadata"]
            results.append(
                RetrievedChunk(
                    chunk_id=record["id"],
                    text=record["text"],
                    doc_name=str(meta.get("doc_name", "unknown")),
                    page_number=int(meta.get("page_number", 1)),
                    score=score,
                    year=str(meta.get("year", "")),
                    source_type=str(meta.get("source_type", "pdf")),
                )
            )
        return results

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
        doc_filter: str | None = None,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Search indexed chunks using vector, bm25, or Reciprocal Rank Fusion hybrid mode."""
        if not query.strip() or not self._records:
            return []

        candidate_k = max(top_k * 3, 15)

        if mode == "vector":
            return self._vector_search(query, limit=top_k, doc_filter=doc_filter)
        if mode == "bm25":
            return self._bm25_search(query, limit=top_k, doc_filter=doc_filter)

        vector_hits = self._vector_search(query, limit=candidate_k, doc_filter=doc_filter)
        bm25_hits = self._bm25_search(query, limit=candidate_k, doc_filter=doc_filter)

        fused_scores: dict[str, float] = {}
        chunk_lookup: dict[str, RetrievedChunk] = {}

        for rank, hit in enumerate(vector_hits, start=1):
            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunk_lookup[hit.chunk_id] = hit

        for rank, hit in enumerate(bm25_hits, start=1):
            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            chunk_lookup.setdefault(hit.chunk_id, hit)

        ranked_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)[:top_k]
        return [
            RetrievedChunk(
                chunk_id=chunk_lookup[cid].chunk_id,
                text=chunk_lookup[cid].text,
                doc_name=chunk_lookup[cid].doc_name,
                page_number=chunk_lookup[cid].page_number,
                score=fused_scores[cid],
                year=chunk_lookup[cid].year,
                source_type=chunk_lookup[cid].source_type,
            )
            for cid in ranked_ids
        ]
