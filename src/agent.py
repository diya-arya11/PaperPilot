"""Stateful Gemini tool-calling agent for multi-document RAG and arXiv lookup."""

from __future__ import annotations

from typing import Any

from google import genai
from google.genai import types

from src.arxiv_tool import papers_to_chunks, search_arxiv
from src.prompts import SYSTEM_PROMPT, AgentAnswer, AgentTraceStep, CitedSource
from src.retriever import HybridRetriever, RetrievedChunk, SearchMode


def _build_tool_declarations() -> types.Tool:
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="search_local_docs",
                description=(
                    "Search the locally indexed PDFs and research notes using hybrid "
                    "(vector + BM25) search. Always call this first."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query for local indexed documents.",
                        },
                        "doc_filter": {
                            "type": "string",
                            "description": "Optional exact document name to restrict the search.",
                        },
                    },
                    "required": ["query"],
                },
            ),
            types.FunctionDeclaration(
                name="rewrite_and_search",
                description=(
                    "Reformulate a weak or ambiguous query with sharper technical keywords "
                    "or acronyms and re-search the local library."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "refined_query": {
                            "type": "string",
                            "description": "Rewritten technical query with specific terms/acronyms.",
                        },
                        "doc_filter": {
                            "type": "string",
                            "description": "Optional exact document name to restrict the search.",
                        },
                    },
                    "required": ["refined_query"],
                },
            ),
            types.FunctionDeclaration(
                name="search_arxiv_papers",
                description=(
                    "Search live arXiv papers when the local library does not contain "
                    "sufficient information, and optionally index their abstracts locally."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "topic_query": {
                            "type": "string",
                            "description": "Keywords or paper title to search on arXiv.",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Number of arXiv papers to fetch (1 to 5).",
                        },
                        "save_to_library": {
                            "type": "boolean",
                            "description": "Whether to save fetched abstracts to the local vector DB.",
                        },
                    },
                    "required": ["topic_query"],
                },
            ),
        ]
    )


class ResearchAgent:
    """Manual tool-calling Gemini agent with explicit step tracing and citation tracking."""

    def __init__(
        self,
        retriever: HybridRetriever,
        api_key: str = "",
        model_name: str = "gemini-3.5-flash",
        top_k: int = 5,
        max_steps: int = 5,
        search_mode: SearchMode = "hybrid",
        client: Any | None = None,
    ) -> None:
        if client is None and not api_key:
            raise ValueError("GEMINI_API_KEY is required unless a client is injected.")
        self.retriever = retriever
        self.client = client or genai.Client(api_key=api_key)
        self.model_name = model_name
        self.top_k = top_k
        self.max_steps = max_steps
        self.search_mode = search_mode
        self._tool = _build_tool_declarations()

    def _format_chunks_for_tool(self, chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
        return [
            {
                "citation": chunk.citation_label(),
                "doc_name": chunk.doc_name,
                "page_number": chunk.page_number,
                "score": round(chunk.score, 4),
                "text": chunk.text,
            }
            for chunk in chunks
        ]

    def _execute_tool(
        self,
        name: str,
        args: dict[str, Any],
        collected_sources: dict[str, CitedSource],
    ) -> tuple[dict[str, Any], str]:
        if name in {"search_local_docs", "rewrite_and_search"}:
            query_key = "refined_query" if name == "rewrite_and_search" else "query"
            query = str(args.get(query_key, "")).strip()
            doc_filter = args.get("doc_filter") or None
            hits = self.retriever.search(
                query=query,
                top_k=self.top_k,
                mode=self.search_mode,
                doc_filter=doc_filter,
            )
            for hit in hits:
                label = hit.citation_label()
                collected_sources[hit.chunk_id] = CitedSource(
                    citation=label,
                    doc_name=hit.doc_name,
                    page_number=hit.page_number,
                    score=round(hit.score, 4),
                    excerpt=hit.text[:350] + ("..." if len(hit.text) > 350 else ""),
                )
            payload = {"hits": self._format_chunks_for_tool(hits), "count": len(hits)}
            summary = f"Found {len(hits)} chunks for '{query}'"
            return payload, summary

        if name == "search_arxiv_papers":
            topic_query = str(args.get("topic_query", "")).strip()
            max_results = max(1, min(int(args.get("max_results", 3)), 5))
            save_to_library = bool(args.get("save_to_library", True))
            papers = search_arxiv(topic_query, max_results=max_results)
            if save_to_library and papers:
                new_chunks = papers_to_chunks(papers)
                self.retriever.add_chunks(new_chunks)
                for p in papers:
                    label = f"[arXiv:{p.arxiv_id}]"
                    collected_sources[f"arxiv_{p.arxiv_id}"] = CitedSource(
                        citation=label,
                        doc_name=f"arXiv:{p.arxiv_id}",
                        page_number=1,
                        score=1.0,
                        excerpt=f"{p.title} — {p.summary[:280]}...",
                    )
            payload = {
                "papers": [
                    {
                        "citation": f"[arXiv:{p.arxiv_id}]",
                        "title": p.title,
                        "authors": p.authors[:4],
                        "year": p.published_year,
                        "summary": p.summary,
                        "pdf_url": p.pdf_url,
                    }
                    for p in papers
                ],
                "count": len(papers),
            }
            summary = f"Fetched {len(papers)} arXiv papers for '{topic_query}'"
            return payload, summary

        return {"error": f"Unknown tool: {name}"}, f"Unknown tool '{name}'"

    def ask(self, question: str, doc_filter: str | None = None) -> AgentAnswer:
        """Run the Gemini tool-calling loop and return a grounded answer with trace."""
        prompt_text = question if not doc_filter else f"[Filter to document: {doc_filter}]\n{question}"
        contents: list[Any] = [prompt_text]
        trace: list[AgentTraceStep] = []
        collected_sources: dict[str, CitedSource] = {}

        base_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[self._tool],
            temperature=0.2,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        final_text = ""
        for step in range(1, self.max_steps + 1):
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=base_config,
            )

            function_calls = getattr(response, "function_calls", None) or []
            if not function_calls:
                final_text = (response.text or "").strip()
                break

            contents.append(response.candidates[0].content)
            response_parts: list[types.Part] = []

            for call in function_calls:
                args = dict(call.args or {})
                if doc_filter and call.name in {"search_local_docs", "rewrite_and_search"} and not args.get("doc_filter"):
                    args["doc_filter"] = doc_filter
                result_payload, summary = self._execute_tool(call.name, args, collected_sources)
                trace.append(
                    AgentTraceStep(
                        step_number=step,
                        tool_name=call.name,
                        arguments=args,
                        result_summary=summary,
                    )
                )
                response_parts.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response={"result": result_payload},
                    )
                )

            contents.append(types.Content(role="user", parts=response_parts))
        else:
            # Step budget exhausted: force a final grounded synthesis without more tool calls.
            synthesis_config = types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=[self._tool],
                temperature=0.2,
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="NONE")
                ),
            )
            final_resp = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=synthesis_config,
            )
            final_text = (final_resp.text or "").strip()

        sources = list(collected_sources.values())
        citations = list(dict.fromkeys(src.citation for src in sources))
        return AgentAnswer(
            answer=final_text or "No response generated.",
            citations=citations,
            trace=trace,
            sources=sources,
        )
