import os
import re
import json
import requests
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

OLLAMA_URL = "http://localhost:11434"
DATA_DIR = "data"
INDEX_ROOT = "faiss_index"
INDEX_VERSION = 2
EMBED_HINTS = ("embed", "bge", "minilm", "mxbai", "arctic", "e5", "gte")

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
    """Normalize stray PDF whitespace and control characters."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _l2_sq_to_similarity(score):
    """Convert squared L2 distance of unit vectors to cosine similarity in [0, 1]."""
    return max(0.0, min(1.0, 1.0 - float(score) / 2.0))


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
    docs = PyPDFDirectoryLoader(DATA_DIR).load()
    if not docs:
        raise ValueError(f"No PDFs found in '{DATA_DIR}'.")

    cleaned_docs = []
    for d in docs:
        text = _clean_text(d.page_content)
        if not text:
            continue
        d.page_content = text
        if "source" in d.metadata:
            d.metadata["source"] = os.path.basename(d.metadata["source"])
        cleaned_docs.append(d)

    if not cleaned_docs:
        raise ValueError("PDFs loaded, but no selectable text was found.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = [c for c in splitter.split_documents(cleaned_docs) if c.page_content.strip()]
    db = FAISS.from_documents(chunks, _make_embeddings(embed_model), normalize_L2=True)
    db.save_local(index_path(embed_model))
    with open(_manifest_file(embed_model), "w") as f:
        json.dump(manifest, f)
    return len(cleaned_docs), len(chunks)


def load_index(embed_model):
    return FAISS.load_local(
        index_path(embed_model),
        _make_embeddings(embed_model),
        allow_dangerous_deserialization=True,
        normalize_L2=True,
    )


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


# ---------- Question answering ----------
def ask(question, db, llm_model, k=5, temperature=0.0, num_ctx=8192, min_similarity=0.35):
    """Return (token_stream, matched_docs, rejected_docs)."""
    results = db.similarity_search_with_score(question, k=k)
    if not results:
        return iter(["I couldn't find that in the documents."]), [], []

    matched, rejected = [], []
    for d, score in results:
        sim = _l2_sq_to_similarity(score)
        d.metadata["score"] = float(score)
        d.metadata["similarity"] = sim
        if sim >= min_similarity:
            matched.append(d)
        else:
            rejected.append(d)

    if not matched:
        best = max(d.metadata["similarity"] for d in rejected)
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