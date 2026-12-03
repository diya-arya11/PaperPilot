"""Streamlit UI for PaperPilot: Agentic Multi-Document & arXiv Research Assistant."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.agent import ResearchAgent
from src.config import get_settings
from src.embeddings import GeminiEmbedder
from src.ingestion import ingest_file
from src.retriever import HybridRetriever, SearchMode

st.set_page_config(page_title="PaperPilot — Agentic RAG Copilot", page_icon="📚", layout="wide")


def _get_retriever(api_key: str) -> HybridRetriever:
    settings = get_settings()
    embedder = GeminiEmbedder(
        api_key=api_key,
        model=settings.embed_model,
        dimensions=settings.embed_dimensions,
    )
    return HybridRetriever(embedder=embedder, persist_dir=settings.chroma_dir)


def main() -> None:
    settings = get_settings()

    st.title("📚 PaperPilot")
    st.caption("Agentic Multi-Document & arXiv Research Assistant • Gemini + Hybrid RAG (ChromaDB + BM25)")

    with st.sidebar:
        st.header("Configuration")
        api_key = st.text_input(
            "Gemini API Key",
            value=settings.gemini_api_key,
            type="password",
            help="Loaded from .env if set, or paste your key for this session.",
        )
        search_mode: SearchMode = st.selectbox(
            "Retrieval Mode",
            options=["hybrid", "vector", "bm25"],
            index=0,
            help="Hybrid fuses Dense Embeddings + BM25 via Reciprocal Rank Fusion.",
        )

        st.divider()
        st.header("Knowledge Base")
        uploaded_files = st.file_uploader(
            "Upload PDFs or Notes (.pdf, .md, .txt)",
            type=["pdf", "md", "txt"],
            accept_multiple_files=True,
        )

        if st.button("Index Uploaded Files", use_container_width=True, disabled=not (api_key and uploaded_files)):
            retriever = _get_retriever(api_key)
            settings.uploads_dir.mkdir(parents=True, exist_ok=True)
            total_chunks = 0
            with st.spinner("Chunking and embedding documents..."):
                for uploaded in uploaded_files:
                    target = settings.uploads_dir / uploaded.name
                    target.write_bytes(uploaded.getbuffer())
                    chunks = ingest_file(
                        target,
                        chunk_size_words=settings.chunk_size_words,
                        overlap_words=settings.chunk_overlap_words,
                    )
                    total_chunks += retriever.add_chunks(chunks)
            st.success(f"Indexed {total_chunks} chunks across {len(uploaded_files)} file(s).")

        sample_path = Path("sample_data/attention_notes.md")
        if sample_path.exists() and st.button(
            "Load Starter Sample Doc",
            use_container_width=True,
            disabled=not api_key,
        ):
            retriever = _get_retriever(api_key)
            chunks = ingest_file(
                sample_path,
                chunk_size_words=settings.chunk_size_words,
                overlap_words=settings.chunk_overlap_words,
            )
            added = retriever.add_chunks(chunks)
            st.success(f"Indexed starter doc ({added} chunks).")

        doc_filter: str | None = None
        if api_key:
            try:
                retriever = _get_retriever(api_key)
                docs = retriever.list_documents()
                st.subheader(f"Indexed Documents ({len(docs)})")
                if docs:
                    doc_filter_choice = st.selectbox(
                        "Filter search to document",
                        options=["All documents", *docs.keys()],
                    )
                    if doc_filter_choice != "All documents":
                        doc_filter = doc_filter_choice
                    for name, count in docs.items():
                        col1, col2 = st.columns([4, 1])
                        col1.markdown(f"`{name}` ({count} chunks)")
                        if col2.button("✕", key=f"del_{name}", help=f"Remove {name}"):
                            retriever.delete_document(name)
                            st.rerun()
                else:
                    st.info("No local docs yet. Upload PDFs, load the sample doc, or ask about a topic to fetch from arXiv.")
            except Exception as exc:
                st.warning(f"Could not load library: {exc}")

    if not api_key:
        st.info("Enter your **Gemini API Key** in the sidebar (or set `GEMINI_API_KEY` in `.env`) to start.")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("trace"):
                with st.expander("Agent Reasoning & Tool Trace"):
                    for step in msg["trace"]:
                        st.markdown(
                            f"**Step {step['step_number']} — `{step['tool_name']}`** "
                            f"`{step['arguments']}` → {step['result_summary']}"
                        )
            if msg.get("sources"):
                with st.expander(f"Retrieved Evidence ({len(msg['sources'])} sources)"):
                    for src in msg["sources"]:
                        st.markdown(f"**{src['citation']}** (score: `{src['score']}`)")
                        st.caption(src["excerpt"])

    if question := st.chat_input("Ask across your papers, compare methods, or search arXiv..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Investigating local library & arXiv..."):
                retriever = _get_retriever(api_key)
                agent = ResearchAgent(
                    retriever=retriever,
                    api_key=api_key,
                    model_name=settings.chat_model,
                    top_k=settings.top_k,
                    max_steps=settings.max_agent_steps,
                    search_mode=search_mode,
                )
                result = agent.ask(question, doc_filter=doc_filter)

            st.markdown(result.answer)

            trace_dicts = [t.model_dump() for t in result.trace]
            source_dicts = [s.model_dump() for s in result.sources]

            if trace_dicts:
                with st.expander("Agent Reasoning & Tool Trace"):
                    for step in trace_dicts:
                        st.markdown(
                            f"**Step {step['step_number']} — `{step['tool_name']}`** "
                            f"`{step['arguments']}` → {step['result_summary']}"
                        )
            if source_dicts:
                with st.expander(f"Retrieved Evidence ({len(source_dicts)} sources)"):
                    for src in source_dicts:
                        st.markdown(f"**{src['citation']}** (score: `{src['score']}`)")
                        st.caption(src["excerpt"])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "trace": trace_dicts,
                    "sources": source_dicts,
                }
            )


if __name__ == "__main__":
    main()
