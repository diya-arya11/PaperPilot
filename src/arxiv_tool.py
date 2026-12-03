"""Lightweight arXiv Atom API client for fetching recent papers on demand."""

from __future__ import annotations

import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from src.ingestion import DocumentChunk, chunk_text, clean_whitespace

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


@dataclass(frozen=True)
class ArxivPaper:
    """Metadata and abstract for an arXiv search result."""

    arxiv_id: str
    title: str
    authors: list[str]
    published_year: str
    summary: str
    pdf_url: str


def parse_arxiv_feed(xml_payload: str) -> list[ArxivPaper]:
    """Parse an arXiv Atom XML response into ArxivPaper records."""
    root = ET.fromstring(xml_payload)
    papers: list[ArxivPaper] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS).strip()
        arxiv_id = raw_id.rsplit("/abs/", maxsplit=1)[-1] if "/abs/" in raw_id else raw_id
        title = clean_whitespace(entry.findtext("atom:title", default="", namespaces=ATOM_NS))
        summary = clean_whitespace(entry.findtext("atom:summary", default="", namespaces=ATOM_NS))
        published = entry.findtext("atom:published", default="", namespaces=ATOM_NS)
        year = published[:4] if len(published) >= 4 else ""
        authors = [
            clean_whitespace(a.findtext("atom:name", default="", namespaces=ATOM_NS))
            for a in entry.findall("atom:author", ATOM_NS)
        ]
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else ""
        papers.append(
            ArxivPaper(
                arxiv_id=arxiv_id,
                title=title,
                authors=[a for a in authors if a],
                published_year=year,
                summary=summary,
                pdf_url=pdf_url,
            )
        )
    return papers


def search_arxiv(query: str, max_results: int = 3, timeout_seconds: int = 12) -> list[ArxivPaper]:
    """Query the public arXiv API for papers matching `query`."""
    params = urllib.parse.urlencode(
        {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    url = f"{ARXIV_API_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "PaperPilot/0.1 (research-assistant)"})
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        xml_payload = resp.read().decode("utf-8")
    return parse_arxiv_feed(xml_payload)


def papers_to_chunks(
    papers: list[ArxivPaper],
    chunk_size_words: int = 350,
    overlap_words: int = 50,
) -> list[DocumentChunk]:
    """Convert arXiv abstracts into DocumentChunks so they can be indexed locally."""
    chunks: list[DocumentChunk] = []
    for paper in papers:
        doc_name = f"arXiv:{paper.arxiv_id}"
        author_text = ", ".join(paper.authors[:4])
        if len(paper.authors) > 4:
            author_text += " et al."
        full_text = f"Title: {paper.title}\nAuthors: {author_text}\nYear: {paper.published_year}\nAbstract: {paper.summary}"
        for idx, piece in enumerate(chunk_text(full_text, chunk_size_words, overlap_words)):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"arxiv_{paper.arxiv_id.replace('/', '_')}_c{idx}",
                    text=piece,
                    doc_name=doc_name,
                    page_number=1,
                    chunk_index=idx,
                    source_type="arxiv",
                    year=paper.published_year,
                )
            )
    return chunks
