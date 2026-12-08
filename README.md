# 📚 PaperPilot — Agentic Multi-Document & arXiv Research Assistant

**PaperPilot** is an AI research copilot powered by **Google Gemini (`gemini-3.5-flash` & `gemini-embedding-001`)**, **Hybrid RAG (ChromaDB + BM25)**, and an **agentic tool-calling loop**. It lets you index multiple PDFs or technical notes, ask cross-document questions with page-level citations, and automatically fetch new papers from the live **arXiv API** when your local library lacks context.

---

## Key Features & Skills Demonstrated

- **LLMs & Generative AI:** Synthesizes cited answers, explanations, and multi-paper comparisons using `gemini-3.5-flash` via the official `google-genai` SDK.
- **Vector Embeddings:** Splits PDFs (`PyMuPDF`) and Markdown/text docs into overlapping chunks with metadata (`doc_name`, `page_number`, `year`) and embeds them with `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`).
- **Vector Databases:** Persistent local storage and metadata filtering (`doc_filter`) in **ChromaDB**.
- **Semantic + Keyword Hybrid Search:** Combines dense vector similarity with sparse **BM25** lexical matching via **Reciprocal Rank Fusion (RRF)** so both conceptual phrasing and exact acronyms (e.g., `RoPE`, `LoRA`, `d_k`) retrieve reliably.
- **Prompt Engineering:** Enforces strict `[doc_name, p. X]` / `[arXiv:ID]` citation grounding and explicit abstention rules when context is missing.
- **Agentic AI:** Explicit multi-step tool-calling loop (`search_local_docs` → `rewrite_and_search` → `search_arxiv_papers`) with step-by-step reasoning traces visible in the UI.

---

## Architecture

```
User Question
     │
     ▼
┌─────────────────────────────────────────┐
│      ResearchAgent (Gemini 3.5 Flash)   │
│  1. search_local_docs (Hybrid RAG)      │
│  2. rewrite_and_search (if hits weak)   │
│  3. search_arxiv_papers (live arXiv)    │
└──────────────┬──────────────────────────┘
               │
       ┌───────┴────────┐
       ▼                ▼
┌─────────────┐  ┌─────────────┐
│  ChromaDB   │  │    BM25     │
│ (Dense Vec) │  │  (Lexical)  │
└──────┬──────┘  └──────┬──────┘
       └───────┬────────┘
               ▼
   Reciprocal Rank Fusion (RRF)
               │
               ▼
  Cited Answer + Tool Trace (Streamlit UI)
```

---

## Project Structure

```
paperpilot/
├── app.py                   # Streamlit chat UI, file uploader, trace & citation viewer
├── eval.py                  # Retrieval benchmark (Vector vs BM25 vs Hybrid RRF)
├── requirements.txt
├── pyproject.toml
├── .env.example
├── sample_data/
│   ├── attention_notes.md   # Starter sample document
│   ├── sample_eval.json     # Starter evaluation questions
│   └── benchmark_eval.json  # 20-question benchmark across 5 AI papers
├── src/
│   ├── config.py            # Environment-driven configuration
│   ├── ingestion.py         # PDF/Markdown loader + overlapping word chunker
│   ├── embeddings.py        # Gemini embeddings + offline test embedder
│   ├── retriever.py         # ChromaDB + BM25 + Reciprocal Rank Fusion
│   ├── arxiv_tool.py        # Lightweight arXiv Atom API client
│   ├── prompts.py           # System prompt & Pydantic trace/source models
│   └── agent.py             # Stateful Gemini tool-calling agent
└── tests/                   # Offline unit tests (pytest)
```

---

## Quickstart

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/diya-arya11/PaperPilot.git
cd PaperPilot
```

Using Python (`3.11–3.12`) or [`uv`](https://docs.astral.sh/uv/):
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add Your Gemini API Key
Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey), then create `.env`:
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here
```

### 3. Run the Streamlit App
```bash
streamlit run app.py
```
Click **"Load Starter Sample Doc"** in the sidebar or upload your own PDFs to start asking questions!

---

## Evaluation & Tests

Run the retrieval comparison benchmark (`Vector` vs `BM25` vs `Hybrid RRF`):
```bash
# 20-question benchmark across 5 PDFs (requires GEMINI_API_KEY in .env):
python eval.py --eval-file sample_data/benchmark_eval.json --docs-dir data/uploads/benchmark

# Starter sample benchmark:
python eval.py --eval-file sample_data/sample_eval.json --docs-dir sample_data

# Or offline smoke test:
python eval.py --offline
```

### Benchmark Results (5 arXiv PDFs, 223 Chunks, 20 Questions)
Evaluated on *Attention Is All You Need*, *LoRA*, *RAG*, *RoFormer (RoPE)*, and *FlashAttention* using `gemini-embedding-001` (`top_k=3`):

| Retrieval Mode | Doc Hit@3 | Keyword Hit@3 |
| :--- | :---: | :---: |
| `vector` (ChromaDB) | 100.0% | 100.0% |
| `bm25` (Lexical) | 100.0% | 100.0% |
| `hybrid` (RRF Fusion) | 100.0% | 100.0% |

Run the unit test suite:
```bash
pytest
```
