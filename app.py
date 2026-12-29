import os
import re
import time
from datetime import datetime
import streamlit as st
from rag import (
    DATA_DIR, list_ollama_models, split_models,
    index_exists, index_is_stale, indexed_sources, build_index, load_index, ask, rewrite_question,
)

STARTER_QUESTIONS = {
    ":material/summarize: What is this document about?": "What is this document about?",
    ":material/lightbulb: Key takeaways": "What are the key takeaways?",
    ":material/group: Who prepared this?": "Who prepared this?",
}

st.set_page_config(page_title="VaultQA", page_icon=":material/library_books:", layout="wide")
st.title("VaultQA")


@st.cache_resource(show_spinner="Loading index...")
def get_db(embed_model):
    return load_index(embed_model)


def _sanitize_filename(name):
    """Strip path parts and unsafe characters from an uploaded PDF filename."""
    base = os.path.basename(name.replace("\\", "/"))
    stem, ext = os.path.splitext(base)
    stem = re.sub(r"[^A-Za-z0-9._ ()-]", "_", stem)
    stem = re.sub(r"_+", "_", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" ._-")
    if not stem:
        stem = "document"
    ext = ext.lower() if ext.lower() == ".pdf" else ".pdf"
    return f"{stem}{ext}"


def _unique_path(directory, filename):
    """Avoid overwriting an existing file by appending _1, _2, etc."""
    stem, ext = os.path.splitext(filename)
    candidate = filename
    n = 1
    while os.path.exists(os.path.join(directory, candidate)):
        candidate = f"{stem}_{n}{ext}"
        n += 1
    return os.path.join(directory, candidate), candidate


def _serialize_docs(docs):
    out = []
    for d in docs:
        out.append({
            "ref": d.metadata.get("ref"),
            "source": os.path.basename(d.metadata.get("source", "document")),
            "page": d.metadata.get("page", 0) + 1,
            "similarity": d.metadata.get("similarity"),
            "match_type": d.metadata.get("match_type"),
            "rerank_score": d.metadata.get("rerank_score"),
            "text": d.page_content,
        })
    return out


def _render_sources(sources, label="Sources"):
    if not sources:
        return
    with st.expander(label):
        for s in sources:
            prefix = f"[{s['ref']}] " if s.get("ref") is not None else ""
            title = f"{prefix}{s['source']} (page {s['page']})"
            if s.get("match_type"):
                title += f" · {s['match_type']}"
            if s.get("similarity") is not None and s["similarity"] > 0:
                title += f" · semantic {s['similarity']:.0%}"
            if s.get("rerank_score") is not None:
                rr = s["rerank_score"]
                title += f" · rerank {rr:.0%}" if rr >= 0.01 else " · rerank <1%"
            st.caption(title)
            st.text(s.get("text", s.get("snippet", "")))


# ---------- Sidebar: settings ----------
with st.sidebar:
    st.header("Settings", anchor=False)

    try:
        installed = list_ollama_models()
    except Exception:
        st.error("Can't reach Ollama. Start the Ollama app and refresh.")
        st.stop()

    chat_models, embed_models = split_models(installed)
    show_all = st.checkbox("Show all models in embedding list", value=False)
    if show_all or not embed_models:
        embed_models = installed
    if not chat_models:
        chat_models = installed

    llm_model = st.selectbox("Chat model", chat_models)
    embed_model = st.selectbox("Embedding model", embed_models)

    if st.button("Refresh models", icon=":material/refresh:", width="stretch"):
        st.rerun()
    st.caption(f"{len(installed)} model(s) installed in Ollama")

    k = st.slider("Chunks to retrieve (k)", 1, 12, 5)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
    num_ctx = st.select_slider("Context window", [2048, 4096, 8192, 16384], value=8192)

    use_memory = st.toggle(
        "Chat memory", value=True,
        help="Rewrites follow-up questions so they make sense on their own. "
             "Skips the extra LLM call for standalone questions.",
    )

    use_rerank = st.toggle(
        "Rerank results", value=True,
        help="Uses a lightweight local ONNX cross-encoder (FlashRank) to reorder "
             "hybrid FAISS + BM25 candidates for higher precision.",
    )

    min_similarity = st.slider(
        "Minimum relevance (higher = stricter)", 0.0, 1.0, 0.35, 0.05,
        help="Cosine similarity cutoff for semantic matches. Strong exact keyword (BM25) "
             "matches still pass. Set to 0% to disable filtering.",
    )

    st.divider()
    st.subheader("Documents", anchor=False)

    # this key resets the uploader after each save
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    uploads = st.file_uploader(
        "Add PDFs", type="pdf", accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if uploads:
        os.makedirs(DATA_DIR, exist_ok=True)
        saved_names = []
        renamed_notes = []
        for f in uploads:
            safe_name = _sanitize_filename(f.name)
            dest_path, final_name = _unique_path(DATA_DIR, safe_name)
            with open(dest_path, "wb") as out:
                out.write(f.getbuffer())
            saved_names.append(final_name)
            if final_name != f.name:
                renamed_notes.append(f"`{f.name}` → `{final_name}`")
        st.session_state.uploader_key += 1
        msg = f"Saved {len(saved_names)} file(s). Rebuild the index to include them."
        if renamed_notes:
            msg += " Renamed: " + ", ".join(renamed_notes) + "."
        st.session_state.upload_msg = msg
        st.rerun()

    if "upload_msg" in st.session_state:
        st.success(st.session_state.pop("upload_msg"))

    os.makedirs(DATA_DIR, exist_ok=True)
    pdf_files = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf"))
    st.caption(f"{len(pdf_files)} PDF(s) in `{DATA_DIR}/`")

    with st.expander("Manage files"):
        if not pdf_files:
            st.caption("No PDFs yet.")
        for f in pdf_files:
            c1, c2 = st.columns([3, 2], vertical_alignment="center")
            c1.caption(f)
            if c2.button("Delete", key=f"del_{f}", icon=":material/delete:", type="tertiary"):
                os.remove(os.path.join(DATA_DIR, f))
                st.rerun()

    has_index = index_exists(embed_model)
    stale = has_index and index_is_stale(embed_model)
    if not has_index:
        st.caption(":red[Index: not built for this embedding model]")
    elif stale:
        st.caption(":orange[Index: out of date — rebuild recommended]")
    else:
        st.caption(":green[Index: ready]")

    if st.button("Build / rebuild index", icon=":material/build:", width="stretch"):
        try:
            with st.spinner(f"Embedding with {embed_model}..."):
                pages, chunks, ocr_skipped = build_index(embed_model)
            get_db.clear()
            st.session_state.build_msg = f"Indexed {pages} pages into {chunks} chunks."
            if ocr_skipped:
                st.session_state.build_warn = (
                    f"{len(ocr_skipped)} page(s) had little/no selectable text and OCR is unavailable "
                    f"(install Tesseract + pytesseract): {', '.join(ocr_skipped[:5])}"
                )
            st.rerun()
        except Exception as e:
            st.error(str(e))

    if "build_msg" in st.session_state:
        st.success(st.session_state.pop("build_msg"))
    if "build_warn" in st.session_state:
        st.warning(st.session_state.pop("build_warn"))

    msgs = st.session_state.get("messages", [])
    if msgs:
        now = datetime.now()
        lines = [
            "# VaultQA chat export",
            f"*{now:%Y-%m-%d %H:%M} · chat model: {llm_model} · embeddings: {embed_model}*",
            "",
        ]
        for m in msgs:
            who = "You" if m["role"] == "user" else "Assistant"
            if m.get("rewritten"):
                lines.append(f"*Searched for: {m['rewritten']}*\n")
            lines.append(f"**{who}:** {m['content']}\n")
            if m.get("sources"):
                lines.append(f"**{m.get('sources_label', 'Sources')}:**")
                for s in m["sources"]:
                    prefix = f"[{s['ref']}] " if s.get("ref") is not None else ""
                    item = f"- {prefix}{s['source']} (page {s['page']})"
                    if s.get("similarity") is not None:
                        item += f" · relevance {s['similarity']:.0%}"
                    lines.append(item)
                lines.append("")
        st.download_button(
            "Export chat",
            "\n".join(lines),
            file_name=f"chat_{now:%Y%m%d_%H%M}.md",
            mime="text/markdown",
            icon=":material/download:",
            width="stretch",
        )

    if st.button("Clear chat", icon=":material/delete_sweep:", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# ---------- Main: chat ----------
if not index_exists(embed_model):
    st.info(f"No index for **{embed_model}** yet. Click **Build / rebuild index** in the sidebar.")
    st.stop()

if stale:
    st.warning(
        "Your documents or index settings changed since this index was built. "
        "Click **Build / rebuild index** in the sidebar for best results."
    )

db = get_db(embed_model)
available_sources = indexed_sources(db)
selected_sources = available_sources
if len(available_sources) > 1:
    with st.sidebar:
        st.divider()
        selected_sources = st.multiselect(
            "Search in documents",
            available_sources,
            default=available_sources,
            help="Limit answers to selected PDFs so unrelated files don't bleed in.",
        )

active_sources = (
    selected_sources
    if len(selected_sources) < len(available_sources)
    else None
)
scope_label = (
    f" · docs: {len(selected_sources)}/{len(available_sources)}"
    if active_sources is not None
    else ""
)
retrieval_mode = "hybrid (FAISS + BM25) + rerank" if use_rerank else "hybrid (FAISS + BM25)"
st.caption(
    f"Chat: `{llm_model}` · Embeddings: `{embed_model}` · "
    f"{retrieval_mode} · k={k} · min relevance={min_similarity:.0%}{scope_label}"
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m.get("rewritten"):
            st.caption(f":material/search: Searched for: *{m['rewritten']}*")
        st.markdown(m["content"])
        if m.get("meta"):
            st.caption(m["meta"])
        if m.get("sources"):
            _render_sources(m["sources"], m.get("sources_label", "Sources"))

if not st.session_state.messages:
    picked = st.pills(
        "Try asking",
        list(STARTER_QUESTIONS.keys()),
        label_visibility="collapsed",
    )
    if picked:
        st.session_state.pending_question = STARTER_QUESTIONS[picked]
        st.rerun()

typed_question = st.chat_input("Ask a question about the documents", submit_mode="disable")
pending_question = st.session_state.pop("pending_question", None)
if question := (pending_question or typed_question):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    rewritten_display = None
    meta = None
    sources_data = []
    sources_label = "Sources"

    with st.chat_message("assistant"):
        try:
            t0 = time.time()

            standalone = question
            if use_memory:
                history = [
                    m for m in st.session_state.messages[:-1]
                    if not m["content"].startswith("Error:")
                ]
                with st.spinner("Understanding your question..."):
                    standalone = rewrite_question(question, history, llm_model)
                if standalone != question:
                    rewritten_display = standalone
                    st.caption(f":material/search: Searched for: *{standalone}*")

            stream, matched, rejected = ask(
                standalone, db, llm_model, k, temperature, num_ctx,
                min_similarity, use_rerank, sources=active_sources,
            )

            answer = st.write_stream(stream)
            elapsed = time.time() - t0
            meta = f"{elapsed:.1f}s · {llm_model}"
            st.caption(meta)

            if matched:
                sources_data = _serialize_docs(matched)
                sources_label = f"Sources ({len(matched)})"
            elif rejected:
                sources_data = _serialize_docs(rejected)
                sources_label = f"Nearest chunks below cutoff ({len(rejected)})"
            _render_sources(sources_data, sources_label)
        except Exception as e:
            answer = f"Error: {e}"
            st.error(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "rewritten": rewritten_display,
        "meta": meta,
        "sources": sources_data,
        "sources_label": sources_label,
    })