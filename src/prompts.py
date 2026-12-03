"""System prompts and structured response models for PaperPilot."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

SYSTEM_PROMPT = """You are PaperPilot, an AI research assistant that answers questions using an indexed library of PDFs/notes and the live arXiv API.

Follow these rules strictly:
1. ALWAYS inspect the local document library first by calling `search_local_docs`.
2. If the first search returns weak or partial matches, call `rewrite_and_search` once with sharper technical keywords, synonyms, or exact acronyms.
3. If the local library does not contain enough information to answer the question (or is empty), call `search_arxiv_papers` to fetch relevant papers from arXiv.
4. Ground every factual claim with inline citations using the exact labels returned by the tools, such as `[attention_notes.md, p. 1]` or `[arXiv:1706.03762v7]`.
5. Never invent citations, numbers, authors, or paper titles. If neither local documents nor arXiv contain the answer, clearly state: "I could not find enough verified context in the indexed documents or arXiv to answer this."
6. When comparing multiple papers or methods, organize your response with clear headings or a concise comparison table.
"""


class AgentTraceStep(BaseModel):
    """Logs one tool call executed by the agent."""

    step_number: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_summary: str


class CitedSource(BaseModel):
    """A retrieved passage used as evidence."""

    citation: str
    doc_name: str
    page_number: int
    score: float
    excerpt: str


class AgentAnswer(BaseModel):
    """Final structured output returned by ResearchAgent."""

    answer: str
    citations: list[str] = Field(default_factory=list)
    trace: list[AgentTraceStep] = Field(default_factory=list)
    sources: list[CitedSource] = Field(default_factory=list)
