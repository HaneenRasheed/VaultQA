# VaultQA

**Chat with your documents, 100% locally.**

VaultQA is a Retrieval-Augmented Generation (RAG) app that answers questions about your PDFs using local models. Nothing leaves your machine: embeddings, vector search, and generation all run through [Ollama](https://ollama.com). Answers are grounded in the retrieved text and shown with numbered source citations mapped directly to exact files and pages.

## Features

- **Hybrid search (FAISS + BM25)** fused with Reciprocal Rank Fusion (RRF), so both semantic questions and exact keyword lookups work well
- **Optional FlashRank reranking** (lightweight local ONNX cross-encoder, no PyTorch required) to reorder top candidates for higher precision
- **Layout-aware PDF parsing & adaptive chunking** via PyMuPDF (reading-order sorting, table extraction, slide-friendly page chunks vs prose chunks, deduplication, and optional Tesseract OCR fallback)
- **Numbered source citations** (`[1]`, `[2]`, ...) mapped in code to file name, page number, relevance score, and the full retrieved chunk text
- **Choose models in the UI**: pick any installed Ollama chat model and embedding model from dropdowns, with a refresh button
- **Model-aware task prefixes**: automatically applies `search_document:` / `search_query:` for `nomic-embed` models and `passage:` / `query:` for `e5` models
- **One index per embedding model**, built on demand from the sidebar, with `manifest.json` staleness detection (tracks PDF changes and index version/prefixes)
- **Smart chat memory**: rewrites follow-up questions into standalone queries only when needed, skipping extra LLM calls for standalone questions
- **Streaming responses** with response timing and persistent source panels across chat history
- **Safe PDF uploads**: sanitizes filenames, prevents silent overwrites (`_1`, `_2`), and lets you manage/delete files from the sidebar
- **Document filter** (when multiple PDFs are indexed): limit retrieval to selected PDFs from the sidebar so unrelated files don't bleed into answers
- **Starter question chips** on an empty chat for quick exploration of newly indexed documents
- **Near-duplicate & boilerplate filtering**: strips repeated headers/footers across pages during indexing and removes heavily overlapping chunks before calling the LLM
- **Markdown chat export** including rewritten queries and source citations
- **Tunable settings**: chunks retrieved (`k`), temperature, context window, and cosine similarity relevance cutoff
- **Fully offline** after the models are downloaded

## How it works

```
PDFs → PyMuPDF (sort + tables + optional OCR) → Adaptive chunking → Prefixed embeddings → FAISS + BM25
                                                                                              │
Question → (Optional rewrite) → Hybrid RRF (FAISS + BM25) → (Optional FlashRank rerank) → Top-k
                                                                                              │
                                         Prompt ([1], [2] excerpts + question) → LLM → Answer + sources
```

1. **Load & clean**: PDFs in `data/` are parsed with PyMuPDF (`sort=True` reading order + table extraction); pages with little selectable text trigger an optional Tesseract OCR fallback if installed.
2. **Adaptive chunk**: slide decks (short average page length) stay intact per slide; dense prose PDFs split on headings/paragraphs (800 chars, 150 overlap); duplicate chunks are removed.
3. **Embed & index**: each chunk is embedded with the selected Ollama embedding model (applying task prefixes where appropriate) and stored in a FAISS index at `faiss_index/<embedding-model>/` with `manifest.json`. A BM25 keyword index is built directly from the stored chunks on load.
4. **Rewrite (if follow-up)**: when chat memory is enabled and a question looks like a follow-up, it is rewritten into a standalone query before retrieval.
5. **Hybrid retrieve & rerank**: FAISS semantic matches and BM25 exact-keyword matches are fused via Reciprocal Rank Fusion (RRF), optionally reranked with FlashRank (`ms-marco-TinyBERT-L-2-v2`), and filtered by the minimum relevance cutoff (exact keyword matches still pass).
6. **Generate**: matching chunks are numbered `[1]`, `[2]`, ... and sent to the selected chat model with a grounded synthesis prompt.
7. **Respond**: the answer streams into the UI with exact numbered source citations (`hybrid`/`semantic`/`keyword`, semantic score, optional rerank score) and full chunk text preserved in chat history and Markdown exports.

## Tech stack

| Layer | Tool |
|---|---|
| Language | Python 3.10 to 3.13 |
| Orchestration | LangChain |
| LLM and embeddings | Ollama (for example `phi4-mini`, `nomic-embed-text`) |
| Vector store & keyword search | FAISS (CPU) + `rank-bm25` (RRF) |
| Reranking | FlashRank (optional, local ONNX) |
| PDF parsing | PyMuPDF (optional Tesseract OCR fallback) |
| UI | Streamlit |

## Getting started

### Prerequisites

- [Python](https://www.python.org/downloads/) 3.10 to 3.13
- [Ollama](https://ollama.com/download) installed and running

### 1. Clone and install

```bash
git clone https://github.com/HaneenRasheed/VaultQA.git
cd vaultQA

python -m venv venv
# macOS/Linux
source venv/bin/activate
# Windows (PowerShell)
venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Pull the models

```bash
ollama pull phi4-mini
ollama pull nomic-embed-text
```

Any chat model works for generation. For the embedding model, use a dedicated one such as `nomic-embed-text`, `mxbai-embed-large`, or `bge-m3`.

### 3. Add your documents

Put PDFs in the `data/` folder, or upload them later from the app sidebar. Use PDFs with selectable text. Scanned image-only PDFs are not supported yet.

### 4. Run the app

```bash
streamlit run app.py
```

Then in the sidebar:

1. Choose a **Chat model** and an **Embedding model**.
2. Click **Build / rebuild index** (needed once per embedding model, and whenever documents or the index format change).
3. Ask questions in the chat box.

## Project structure

```
vaultQA/
├── app.py              # Streamlit UI
├── rag.py              # PyMuPDF, adaptive chunking, FAISS+BM25 hybrid, FlashRank, generation
├── requirements.txt
├── tests/
│   └── test_vaultqa.py # Automated unit & AppTest smoke tests
├── data/               # Your PDFs (not committed)
├── faiss_index/        # Generated indexes + manifest.json per embedding model
└── README.md
```

## Configuration

| Setting | Where | Default | Notes |
|---|---|---|---|
| Chat model | Sidebar | first installed | Any Ollama chat model |
| Embedding model | Sidebar | first embedding-like model | Each gets its own index |
| Chunks retrieved (`k`) | Sidebar | 5 | Range 1–12 |
| Temperature | Sidebar | 0.0 | Keep low for factual answers |
| Context window | Sidebar | 8192 | Prevents silent truncation of context |
| Chat memory | Sidebar | On | Rewrites follow-up questions only when needed |
| Rerank results | Sidebar | On | Lightweight FlashRank cross-encoder reranking |
| Minimum relevance | Sidebar | 35% | Cosine similarity cutoff (keyword hits still pass; 0% disables) |
| Chunk size / overlap | `rag.py` (`build_index`) | 800 / 150 | Rebuild the index after changing |
| Ollama URL | `rag.py` (`OLLAMA_URL`) | `http://localhost:11434` | Used for discovery, embeddings, and generation |

## Design decisions

- **One index per embedding model.** Different embedding models produce vectors with different dimensions and spaces, so an index can only be searched with the model and prefixes that built it.
- **Numbered `[1]`, `[2]` citations.** Small local models sometimes misquote inline page numbers. Tagging excerpts `[1]`, `[2]` and mapping them in Python keeps citations aligned with the exact source files and pages.
- **Cosine similarity cutoff.** Squared L2 distances are converted to intuitive 0%–100% cosine similarity. A modest default cutoff (`35%`) lets broad or loosely worded questions reach the LLM while still exposing below-cutoff chunks when nothing passes.
- **Smart follow-up rewriting.** A lightweight heuristic skips `rewrite_question()` for clearly standalone questions, avoiding an unnecessary LLM call on every turn.
- **FAISS for simplicity.** It's fast, needs no server, and is easy to ship. Chroma would add metadata filtering and built-in persistence.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Can't reach Ollama` in the sidebar | Start the Ollama app or run `ollama serve` |
| `No index for <model> yet` | Click **Build / rebuild index** in the sidebar |
| `Index: out of date` | Click **Build / rebuild index** after adding/removing PDFs or upgrading VaultQA |
| `No PDFs found` | Add `.pdf` files to `data/` and rebuild |
| Pylance `Import could not be resolved` | In VS Code, run **Python: Select Interpreter** and choose the `venv` one |
| Embedding model missing from the dropdown | Tick **Show all models in embedding list** |
| Slow answers | Lower `k`, use a smaller model, turn off **Chat memory**, or confirm Ollama is using your GPU |
| Weak or missing answers | Check the **Sources** / **Nearest chunks below cutoff** panel first; lower **Minimum relevance**, raise `k`, or try another embedding model |

## Tests

```bash
python -m unittest discover -s tests -v
```

## Limitations

- PDF only; OCR requires installing `tesseract` + `pytesseract` separately
- Answer quality depends on the local model size and hardware
- Rebuilding re-embeds all documents (no incremental indexing yet)

## Privacy

All processing happens locally. Documents, embeddings, and questions are never sent to external services. Do not commit private documents or their indexes to a public repository (see `.gitignore`).

## Suggested `.gitignore`

```
venv/
__pycache__/
data/
faiss_index/
.env
```

## License

MIT.

## Acknowledgements

[LangChain](https://www.langchain.com/) · [Ollama](https://ollama.com) · [FAISS](https://github.com/facebookresearch/faiss) · [Streamlit](https://streamlit.io)
