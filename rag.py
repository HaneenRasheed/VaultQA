import os
import re
import json
import shutil
import requests
from dataclasses import dataclass
import pymupdf
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

OLLAMA_URL = "http://localhost:11434"
DATA_DIR = "data"
INDEX_ROOT = "faiss_index"
RERANK_CACHE_DIR = os.path.join(INDEX_ROOT, ".flashrank_cache")
RERANK_MODEL = "ms-marco-TinyBERT-L-2-v2"
INDEX_VERSION = 3
PARSER_NAME = "pymupdf-sort"
SLIDE_AVG_CHARS = 900
MIN_TEXT_CHARS = 20
RRF_K = 60
EMBED_HINTS = ("embed", "bge", "minilm", "mxbai", "arctic", "e5", "gte")

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "can", "this", "that", "these", "those", "it", "its", "what",
    "which", "who", "whom", "whose", "when", "where", "why", "how", "about", "into",
    "me", "my", "we", "our", "you", "your", "they", "them", "their", "there", "here",
    "some", "any", "all", "tell", "give", "show", "explain", "list", "please",
    "made", "make", "get", "got", "one", "also", "like", "more", "most",
})

_RANKER = None
_RANKER_FAILED = False

PROMPT = ChatPromptTemplate.from_template("""You are a helpful, thorough assistant answering questions about the user's documents.
Answer using ONLY the context excerpts below. Combine information from all relevant excerpts to give a complete, well-structured answer (use bullet points when listing multiple items, and include supporting details from the context).
For broad or open-ended questions (such as summaries, main points, takeaways, or what the document is about), synthesize all key topics present in the context.
Cite the supporting excerpt number(s) in square brackets (e.g. [1] or [2][3]) using ONLY the numbers shown below. Do not write page numbers or filenames yourself.
If the context genuinely does not contain the information needed to answer, say "I couldn't find that in the documents." and do not invent facts.

Context:
{context}

Question: {question}

Answer:""")

REWRITE_PROMPT = ChatPromptTemplate.from_template("""Given the chat history and a follow-up question, rewrite the follow-up as one standalone question that makes sense without the history. Replace pronouns like "it", "that" or "they" with what they refer to. If the question is already standalone, return it unchanged. Output ONLY the question, nothing else.

Chat history:
{history}

Follow-up question: {question}

Standalone question:""")


@dataclass
class HybridStore:
    """Pairs a FAISS vector store with an in-memory BM25 keyword index."""
    faiss_db: FAISS
    docs: list
    bm25: BM25Okapi | None
    doc_keys: list


class PrefixedEmbeddings(Embeddings):
    """Wraps OllamaEmbeddings with model-specific document/query task prefixes."""

    def __init__(self, model, doc_prefix="", query_prefix="", base_url=OLLAMA_URL):
        self.inner = OllamaEmbeddings(model=model, base_url=base_url)
        self.doc_prefix = doc_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts):
        return self.inner.embed_documents([f"{self.doc_prefix}{t}" for t in texts])

    def embed_query(self, text):
        return self.inner.embed_query(f"{self.query_prefix}{text}")


def _embed_prefixes(embed_model):
    """Return (document_prefix, query_prefix) for models trained with task prefixes."""
    name = embed_model.lower()
    if "nomic-embed" in name:
        return "search_document: ", "search_query: "
    if "e5" in name:
        return "passage: ", "query: "
    return "", ""


def _make_embeddings(embed_model):
    doc_prefix, query_prefix = _embed_prefixes(embed_model)
    return PrefixedEmbeddings(embed_model, doc_prefix, query_prefix, base_url=OLLAMA_URL)


def _clean_text(text):
    """Normalize stray PDF whitespace, alignment padding, and control characters."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _tokenize(text):
    """Lowercase alphanumeric tokens (retains numbers like '12' or '2026')."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _meaningful_tokens(text):
    return [t for t in _tokenize(text) if t not in _STOPWORDS and len(t) > 1]


def _doc_key(doc):
    """Stable key identifying a chunk across FAISS and BM25."""
    return (
        doc.metadata.get("source", ""),
        doc.metadata.get("page", 0),
        hash(doc.page_content),
    )


def _l2_sq_to_similarity(score):
    """Convert squared L2 distance of unit vectors to cosine similarity in [0, 1]."""
    return max(0.0, min(1.0, 1.0 - float(score) / 2.0))


def _ocr_available():
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
        return True
    except ImportError:
        return False


def _ocr_page(page):
    """Run Tesseract OCR on a PyMuPDF page when selectable text is missing."""
    import io
    from PIL import Image
    import pytesseract

    pix = page.get_pixmap(dpi=200)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return _clean_text(pytesseract.image_to_string(img))


def _extract_tables_markdown(page):
    """Append compact markdown tables when real multi-column tables are detected."""
    tables_md = []
    try:
        found = page.find_tables()
    except Exception:
        return []
    for table in found.tables:
        if table.row_count >= 2 and table.col_count >= 2:
            md = table.to_markdown().strip()
            if md:
                tables_md.append(md)
    return tables_md


def _strip_repeated_lines(page_texts, min_pages=4, min_ratio=0.6):
    """Remove boilerplate header/footer lines repeated across most pages of a PDF."""
    if len(page_texts) < min_pages:
        return page_texts
    counts = {}
    for text in page_texts:
        seen = set()
        for line in text.splitlines():
            s = line.strip()
            if s and len(s) <= 100 and s not in seen:
                seen.add(s)
                counts[s] = counts.get(s, 0) + 1
    threshold = max(min_pages - 1, int(len(page_texts) * min_ratio + 0.9999))
    boilerplate = {line for line, c in counts.items() if c >= threshold}
    if not boilerplate:
        return page_texts
    cleaned = []
    for text in page_texts:
        kept = [line for line in text.splitlines() if line.strip() not in boilerplate]
        cleaned.append(_clean_text("\n".join(kept)))
    return cleaned


def _dedupe_near_duplicates(docs, threshold=0.80):
    """Drop lower-ranked chunks that heavily overlap an already-kept chunk."""
    kept = []
    kept_token_sets = []
    for d in docs:
        tokens = set(_meaningful_tokens(d.page_content)) or set(_tokenize(d.page_content))
        if not tokens:
            continue
        is_dup = False
        for prev in kept_token_sets:
            union = len(tokens | prev)
            if union and (len(tokens & prev) / union) >= threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(d)
            kept_token_sets.append(tokens)
    return kept


def indexed_sources(store):
    """Return sorted unique PDF filenames present in the loaded index."""
    if isinstance(store, HybridStore):
        docs = store.docs
    else:
        docs = list(getattr(getattr(store, "docstore", None), "_dict", {}).values())
    return sorted({os.path.basename(d.metadata.get("source", "")) for d in docs if d.metadata.get("source")})


def _load_pdfs(data_dir):
    """Load PDFs with PyMuPDF (reading-order sorted) and optional OCR fallback."""
    if not os.path.isdir(data_dir):
        return [], []
    pdf_files = sorted(f for f in os.listdir(data_dir) if f.lower().endswith(".pdf"))
    can_ocr = _ocr_available()
    docs = []
    ocr_skipped = []

    for fname in pdf_files:
        path = os.path.join(data_dir, fname)
        raw_pages = []
        with pymupdf.open(path) as pdf:
            for page_idx, page in enumerate(pdf):
                text = _clean_text(page.get_text("text", sort=True))
                used_ocr = False

                if len(text) < MIN_TEXT_CHARS:
                    if can_ocr:
                        ocr_text = _ocr_page(page)
                        if len(ocr_text) >= MIN_TEXT_CHARS:
                            text = ocr_text
                            used_ocr = True
                    if not text or len(text) < MIN_TEXT_CHARS:
                        ocr_skipped.append(f"{fname} (page {page_idx + 1})")
                        if not text:
                            continue

                tables_md = _extract_tables_markdown(page)
                if tables_md:
                    # Only append tables that carry text not already trivially duplicated
                    extra = [t for t in tables_md if t[:40] not in text]
                    if extra:
                        text = text + "\n\n" + "\n\n".join(extra)

                raw_pages.append((page_idx, text, used_ocr))

        stripped_texts = _strip_repeated_lines([t for _, t, _ in raw_pages])
        for (page_idx, _, used_ocr), text in zip(raw_pages, stripped_texts):
            if not text:
                continue
            meta = {"source": fname, "page": page_idx}
            if used_ocr:
                meta["ocr"] = True
            docs.append(Document(page_content=text, metadata=meta))

    return docs, ocr_skipped


def _chunk_documents(docs, chunk_size=800, chunk_overlap=150):
    """Adaptive chunking: keep slide pages intact; split dense prose semantically."""
    by_source = {}
    for d in docs:
        by_source.setdefault(d.metadata.get("source", ""), []).append(d)

    prose_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n# ", "\n\n", "\n", ". ", " ", ""],
    )
    slide_overflow_limit = int(chunk_size * 1.4)

    chunks = []
    seen = set()

    for _, file_docs in sorted(by_source.items()):
        avg_chars = sum(len(d.page_content) for d in file_docs) / max(len(file_docs), 1)
        is_slide_deck = avg_chars < SLIDE_AVG_CHARS

        for d in file_docs:
            if is_slide_deck and len(d.page_content) <= slide_overflow_limit:
                d.metadata["chunk_type"] = "slide"
                candidates = [d]
            else:
                split_docs = prose_splitter.split_documents([d])
                for s in split_docs:
                    s.metadata["chunk_type"] = "slide" if is_slide_deck else "prose"
                candidates = split_docs

            for c in candidates:
                body = c.page_content.strip()
                if not body:
                    continue
                norm = re.sub(r"\s+", " ", body.lower())
                if norm in seen:
                    continue
                seen.add(norm)
                chunks.append(c)

    return chunks


def _get_ranker():
    """Lazy-load FlashRank ONNX cross-encoder; returns None if unavailable/offline."""
    global _RANKER, _RANKER_FAILED
    if _RANKER is not None:
        return _RANKER
    if _RANKER_FAILED:
        return None
    try:
        from flashrank import Ranker
        os.makedirs(RERANK_CACHE_DIR, exist_ok=True)
        _RANKER = Ranker(model_name=RERANK_MODEL, cache_dir=RERANK_CACHE_DIR)
        return _RANKER
    except Exception:
        _RANKER_FAILED = True
        return None


def _rerank_docs(question, docs):
    """Reorder candidate chunks with FlashRank; gracefully falls back on error."""
    if len(docs) <= 1:
        return docs
    ranker = _get_ranker()
    if ranker is None:
        return docs
    try:
        from flashrank import RerankRequest
        passages = [{"id": i, "text": d.page_content} for i, d in enumerate(docs)]
        ranked = ranker.rerank(RerankRequest(query=question, passages=passages))
        if not ranked:
            return docs
        top_score = max(float(item["score"]) for item in ranked)
        if top_score < 0.01:
            return docs   # low-confidence rerank: preserve hybrid RRF ordering
        reordered = []
        for item in ranked:
            doc = docs[item["id"]]
            doc.metadata["rerank_score"] = float(item["score"])
            reordered.append(doc)
        return reordered
    except Exception:
        return docs


# ---------- Model discovery ----------
def list_ollama_models():
    """Return names of all models installed in Ollama."""
    r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    r.raise_for_status()
    return sorted(m["name"] for m in r.json().get("models", []))


def split_models(names):
    """Guess which installed models are embedding models by name."""
    embed = [n for n in names if any(h in n.lower() for h in EMBED_HINTS)]
    chat = [n for n in names if n not in embed]
    return chat, embed


# ---------- Index management (one index per embedding model) ----------
def index_path(embed_model):
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", embed_model)
    return os.path.join(INDEX_ROOT, safe)


def index_exists(embed_model):
    return os.path.exists(os.path.join(index_path(embed_model), "index.faiss"))


def _pdf_manifest():
    """Snapshot of the PDFs in data/: {filename: [size, modified_time]}."""
    out = {}
    if os.path.isdir(DATA_DIR):
        for f in sorted(os.listdir(DATA_DIR)):
            if f.lower().endswith(".pdf"):
                s = os.stat(os.path.join(DATA_DIR, f))
                out[f] = [s.st_size, int(s.st_mtime)]
    return out


def _manifest_file(embed_model):
    return os.path.join(index_path(embed_model), "manifest.json")


def _expected_manifest(embed_model):
    doc_prefix, query_prefix = _embed_prefixes(embed_model)
    return {
        "version": INDEX_VERSION,
        "parser": PARSER_NAME,
        "prefixes": [doc_prefix, query_prefix],
        "files": _pdf_manifest(),
    }


def index_is_stale(embed_model):
    """True if the PDFs or index format changed since this index was built."""
    if not index_exists(embed_model):
        return False
    try:
        with open(_manifest_file(embed_model)) as f:
            return json.load(f) != _expected_manifest(embed_model)
    except (FileNotFoundError, ValueError):
        return True   # old index with no manifest: rebuild once


def build_index(embed_model, chunk_size=800, chunk_overlap=150):
    manifest = _expected_manifest(embed_model)
    docs, ocr_skipped = _load_pdfs(DATA_DIR)
    if not docs:
        if ocr_skipped:
            raise ValueError(
                "PDFs loaded, but no selectable text was found (looks scanned). "
                "Install Tesseract + pytesseract to enable OCR."
            )
        raise ValueError(f"No PDFs found in '{DATA_DIR}'.")

    chunks = _chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise ValueError("PDFs loaded, but no usable text chunks were extracted.")

    db = FAISS.from_documents(chunks, _make_embeddings(embed_model), normalize_L2=True)
    db.save_local(index_path(embed_model))
    with open(_manifest_file(embed_model), "w") as f:
        json.dump(manifest, f)
    return len(docs), len(chunks), ocr_skipped


def load_index(embed_model):
    faiss_db = FAISS.load_local(
        index_path(embed_model),
        _make_embeddings(embed_model),
        allow_dangerous_deserialization=True,
        normalize_L2=True,
    )
    docs = list(getattr(faiss_db.docstore, "_dict", {}).values())
    doc_keys = [_doc_key(d) for d in docs]
    tokenized = [_tokenize(d.page_content) for d in docs]
    bm25 = BM25Okapi(tokenized) if tokenized and any(tokenized) else None
    return HybridStore(faiss_db=faiss_db, docs=docs, bm25=bm25, doc_keys=doc_keys)


# ---------- Follow-up question rewriting ----------
_FOLLOWUP_START_RE = re.compile(
    r"^(and|also|but|or|so|then|what about|how about|tell me more|explain more|elaborate|continue|more on|why|when|where)\b",
    re.IGNORECASE,
)
_FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b(it|its|they|them|their|theirs|he|him|his|she|her|hers|those|these|same|former|latter|above|else|more)\b",
    re.IGNORECASE,
)
_STANDALONE_DEMO_RE = re.compile(
    r"\b(this|that)\s+(?!document|pdf|file|report|presentation|paper|slide|slides|guide|deck|book|article|text)\w+",
    re.IGNORECASE,
)


def _needs_rewrite(question, history):
    """Heuristic check to skip extra LLM rewrite calls for standalone questions."""
    if not history:
        return False
    q = question.strip()
    if len(q.split()) <= 3:
        return True
    if _FOLLOWUP_START_RE.search(q):
        return True
    if _FOLLOWUP_PRONOUN_RE.search(q):
        return True
    if _STANDALONE_DEMO_RE.search(q):
        return True
    return False


def rewrite_question(question, history, llm_model, max_turns=6):
    """Turn a follow-up into a standalone question using recent chat history."""
    if not _needs_rewrite(question, history):
        return question
    recent = history[-max_turns:]
    text = "\n".join(f"{m['role'].title()}: {m['content'][:500]}" for m in recent)
    try:
        llm = ChatOllama(
            model=llm_model, temperature=0, num_ctx=4096, base_url=OLLAMA_URL
        )
        out = (REWRITE_PROMPT | llm).invoke(
            {"history": text, "question": question}
        ).content.strip()
    except Exception:
        return question                      # never block the answer
    out = out.strip('"').split("\n")[0].strip()
    if not out or len(out) > 3 * len(question) + 200:
        return question                      # model rambled, so fall back
    return out


# ---------- Hybrid retrieval & question answering ----------
def _hybrid_retrieve(question, store, k=5, use_rerank=True, sources=None):
    """Fuse FAISS semantic hits with BM25 keyword hits using RRF, then optionally rerank."""
    # Allow raw FAISS object if a caller passes one directly
    if isinstance(store, HybridStore):
        faiss_db, docs, bm25, doc_keys = store.faiss_db, store.docs, store.bm25, store.doc_keys
    else:
        faiss_db, docs, bm25, doc_keys = store, [], None, []

    allowed = None
    if sources is not None:
        allowed = {os.path.basename(s) for s in sources}
        if not allowed:
            return []

    pool_k = max(k * 4, 20)
    if docs:
        pool_k = min(len(docs), pool_k)

    if allowed is not None:
        fetch_k = len(docs) if docs else max(pool_k * 3, 50)
        dense_results = faiss_db.similarity_search_with_score(
            question,
            k=pool_k,
            filter=lambda meta: os.path.basename(meta.get("source", "")) in allowed,
            fetch_k=fetch_k,
        )
    else:
        dense_results = faiss_db.similarity_search_with_score(question, k=pool_k)

    by_key = {}
    dense_ranks = {}
    for rank, (d, score) in enumerate(dense_results, start=1):
        key = _doc_key(d)
        # Clone metadata so cached docstore entries are never mutated across queries
        doc_copy = Document(page_content=d.page_content, metadata=dict(d.metadata))
        doc_copy.metadata["score"] = float(score)
        doc_copy.metadata["similarity"] = _l2_sq_to_similarity(score)
        doc_copy.metadata["bm25_score"] = 0.0
        by_key[key] = doc_copy
        dense_ranks[key] = rank

    bm25_ranks = {}
    meaningful = set(_meaningful_tokens(question))
    if bm25 is not None and meaningful:
        q_tokens = list(meaningful)
        scores = bm25.get_scores(q_tokens)
        eligible = (
            i for i, s in enumerate(scores)
            if s > 0 and (allowed is None or os.path.basename(docs[i].metadata.get("source", "")) in allowed)
        )
        ranked_idx = sorted(eligible, key=lambda i: scores[i], reverse=True)[:pool_k]
        for rank, idx in enumerate(ranked_idx, start=1):
            key = doc_keys[idx]
            bm25_ranks[key] = rank
            if key not in by_key:
                orig = docs[idx]
                doc_copy = Document(page_content=orig.page_content, metadata=dict(orig.metadata))
                doc_copy.metadata["similarity"] = 0.0
                by_key[key] = doc_copy
            by_key[key].metadata["bm25_score"] = float(scores[idx])

    fused = []
    for key, doc in by_key.items():
        dr = dense_ranks.get(key)
        br = bm25_ranks.get(key)
        rrf = (1.0 / (RRF_K + dr) if dr else 0.0) + (0.85 / (RRF_K + br) if br else 0.0)
        doc.metadata["rrf_score"] = float(rrf)
        if dr and br:
            doc.metadata["match_type"] = "hybrid"
        elif br:
            doc.metadata["match_type"] = "keyword"
        else:
            doc.metadata["match_type"] = "semantic"
        fused.append(doc)

    fused.sort(key=lambda d: d.metadata["rrf_score"], reverse=True)
    fused = _dedupe_near_duplicates(fused)

    if use_rerank and fused:
        rerank_pool = fused[: min(len(fused), max(k * 3, 12))]
        fused = _rerank_docs(question, rerank_pool)

    return fused


def ask(
    question,
    db,
    llm_model,
    k=5,
    temperature=0.0,
    num_ctx=8192,
    min_similarity=0.35,
    use_rerank=True,
    sources=None,
):
    """Return (token_stream, matched_docs, rejected_docs)."""
    if sources is not None and len(sources) == 0:
        return iter(["No documents selected. Choose at least one PDF in the sidebar."]), [], []

    candidates = _hybrid_retrieve(question, db, k=k, use_rerank=use_rerank, sources=sources)
    if not candidates:
        return iter(["I couldn't find that in the documents."]), [], []

    matched, rejected = [], []
    for d in candidates:
        sim = d.metadata.get("similarity", 0.0)
        keyword_hit = d.metadata.get("bm25_score", 0.0) > 0
        if sim >= min_similarity or keyword_hit:
            matched.append(d)
        else:
            rejected.append(d)

    matched = matched[:k]
    rejected = rejected[:k]

    if not matched:
        best = max(d.metadata.get("similarity", 0.0) for d in rejected)
        msg = (
            "I couldn't find that in the documents.\n\n"
            f"*(Closest match relevance: {best:.0%}, cutoff: {min_similarity:.0%})*"
        )
        return iter([msg]), [], rejected

    context_blocks = []
    for i, d in enumerate(matched, start=1):
        d.metadata["ref"] = i
        context_blocks.append(f"[{i}]\n{d.page_content}")
    context = "\n\n".join(context_blocks)

    llm = ChatOllama(
        model=llm_model,
        temperature=temperature,
        num_ctx=num_ctx,
        base_url=OLLAMA_URL,
    )
    chain = PROMPT | llm
    stream = (c.content for c in chain.stream({"context": context, "question": question}))
    return stream, matched, rejected