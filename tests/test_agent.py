"""Unit tests for the ResearchAgent tool-calling loop with a mocked Gemini client."""

from types import SimpleNamespace

from src.agent import ResearchAgent
from src.embeddings import DeterministicTestEmbedder
from src.ingestion import DocumentChunk
from src.retriever import HybridRetriever


class _FakeModels:
    def __init__(self, scripted_responses: list[SimpleNamespace]) -> None:
        self._responses = list(scripted_responses)
        self.calls: list[dict] = []

    def generate_content(self, model: str, contents: list, config: object) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        return self._responses.pop(0)


class _FakeGeminiClient:
    def __init__(self, scripted_responses: list[SimpleNamespace]) -> None:
        self.models = _FakeModels(scripted_responses)


def test_agent_executes_local_search_and_query_rewrite_with_citations() -> None:
    retriever = HybridRetriever(embedder=DeterministicTestEmbedder(), persist_dir=None, collection_name="test_agent")
    retriever.add_chunks(
        [
            DocumentChunk(
                chunk_id="attn_1",
                text="Scaled Dot-Product Attention divides by sqrt(d_k) to prevent small softmax gradients.",
                doc_name="attention_notes.md",
                page_number=1,
                chunk_index=0,
            )
        ]
    )

    step1 = SimpleNamespace(
        function_calls=[SimpleNamespace(name="search_local_docs", args={"query": "attention scaling"})],
        candidates=[SimpleNamespace(content={"role": "model", "parts": ["call1"]})],
        text="",
    )
    step2 = SimpleNamespace(
        function_calls=[SimpleNamespace(name="rewrite_and_search", args={"refined_query": "sqrt(d_k) softmax gradients"})],
        candidates=[SimpleNamespace(content={"role": "model", "parts": ["call2"]})],
        text="",
    )
    step3 = SimpleNamespace(
        function_calls=[],
        candidates=[SimpleNamespace(content={"role": "model", "parts": ["done"]})],
        text="Attention scales dot products by sqrt(d_k) to avoid tiny softmax gradients [attention_notes.md, p. 1].",
    )

    agent = ResearchAgent(
        retriever=retriever,
        client=_FakeGeminiClient([step1, step2, step3]),
        max_steps=5,
    )
    result = agent.ask("Why does attention scale dot products?")

    assert "sqrt(d_k)" in result.answer
    assert [step.tool_name for step in result.trace] == ["search_local_docs", "rewrite_and_search"]
    assert "[attention_notes.md, p. 1]" in result.citations
    assert len(result.sources) == 1


def test_agent_fetches_from_arxiv_when_requested(monkeypatch) -> None:
    from src.arxiv_tool import ArxivPaper

    fake_papers = [
        ArxivPaper(
            arxiv_id="1706.03762v7",
            title="Attention Is All You Need",
            authors=["Ashish Vaswani"],
            published_year="2017",
            summary="We propose the Transformer architecture based solely on attention mechanisms.",
            pdf_url="https://arxiv.org/pdf/1706.03762v7.pdf",
        )
    ]
    monkeypatch.setattr("src.agent.search_arxiv", lambda query, max_results=3: fake_papers)

    retriever = HybridRetriever(embedder=DeterministicTestEmbedder(), persist_dir=None, collection_name="test_arxiv_agent")
    step1 = SimpleNamespace(
        function_calls=[
            SimpleNamespace(
                name="search_arxiv_papers",
                args={"topic_query": "Attention Is All You Need", "max_results": 1, "save_to_library": True},
            )
        ],
        candidates=[SimpleNamespace(content={"role": "model", "parts": ["call_arxiv"]})],
        text="",
    )
    step2 = SimpleNamespace(
        function_calls=[],
        candidates=[SimpleNamespace(content={"role": "model", "parts": ["final"]})],
        text="The Transformer relies solely on attention mechanisms [arXiv:1706.03762v7].",
    )

    agent = ResearchAgent(retriever=retriever, client=_FakeGeminiClient([step1, step2]), max_steps=4)
    result = agent.ask("What did Vaswani 2017 propose?")

    assert result.trace[0].tool_name == "search_arxiv_papers"
    assert "[arXiv:1706.03762v7]" in result.citations
    assert retriever.count() == 1
