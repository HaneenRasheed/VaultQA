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
    ":material/summarize: Summarize this document": "What is this document about?",
    ":material/lightbulb: Key takeaways": "What are the key takeaways?",
    ":material/group: Who prepared this?": "Who prepared this?",
}

st.set_page_config(
    page_title="VaultQA",
    page_icon=":material/menu_book:",
    layout="centered",
    initial_sidebar_state="expanded",
)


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
    with st.expander(label, icon=":material/menu_book:"):
        for s in sources:
            parts = []
            if s.get("ref") is not None:
                parts.append(f":blue-badge[[{s['ref']}]]")
            parts.append(f"**{s['source']}** · p. {s['page']}")
            if s.get("match_type"):
                parts.append(f":gray-badge[{s['match_type']}]")
            scores = []
            if s.get("similarity") is not None and s["similarity"] > 0:
                scores.append(f"sim {s['similarity']:.0%}")
            if s.get("rerank_score") is not None:
                rr = s["rerank_score"]
                scores.append(f"rerank {rr:.0%}" if rr >= 0.01 else "rerank <1%")
            st.markdown(" ".join(parts))
            if scores:
                st.caption(" · ".join(scores))
            with st.container(border=True):
                st.text(s.get("text", s.get("snippet", "")))


def _build_export_markdown(msgs, llm_model, embed_model):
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
    return "\n".join(lines), f"chat_{now:%Y%m%d_%H%M}.md"


# ---------- Check Ollama ----------
try:
    installed = list_ollama_models()
except Exception:
    st.title("VaultQA", anchor=False)
    st.error("Can't reach Ollama. Start the Ollama app and refresh.", icon=":material/cloud_off:")
    st.stop()

chat_models, embed_models_detected = split_models(installed)
if not chat_models:
    chat_models = installed
if not embed_models_detected:
    embed_models_detected = installed

os.makedirs(DATA_DIR, exist_ok=True)
pdf_files = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf"))

# ---------- Sidebar: calm, progressive-disclosure layout ----------
with st.sidebar:
    st.subheader("VaultQA", anchor=False)
    st.caption("Local PDF assistant powered by Ollama")

    # Documents (primary workflow)
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    uploads = st.file_uploader(
        "Upload PDFs",
        type="pdf",
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
        label_visibility="collapsed",
        help="Add PDFs with selectable text to your local library.",
    )
    if uploads:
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
        msg = f"Saved {len(saved_names)} file(s). Build the index to include them."
        if renamed_notes:
            msg += " Renamed: " + ", ".join(renamed_notes) + "."
        st.session_state.upload_msg = msg
        st.rerun()

    if "upload_msg" in st.session_state:
        st.toast(st.session_state.pop("upload_msg"), icon=":material/upload_file:")

    with st.expander(f"Files ({len(pdf_files)})", icon=":material/folder:"):
        if not pdf_files:
            st.caption("No PDFs yet. Drop files above to start.")
        for f in pdf_files:
            c1, c2 = st.columns([3, 2], vertical_alignment="center")
            c1.caption(f)
            if c2.button("Delete", key=f"del_{f}", icon=":material/delete:", type="tertiary", help=f"Remove {f}"):
                os.remove(os.path.join(DATA_DIR, f))
                st.rerun()

    # Models
    show_all = st.session_state.get("show_all_models", False)
    embed_options = installed if show_all else embed_models_detected
    llm_model = st.selectbox("Chat model", chat_models)
    embed_model = st.selectbox("Embedding model", embed_options)

    # Index status & action
    has_index = index_exists(embed_model)
    stale = has_index and index_is_stale(embed_model)
    if not has_index:
        st.badge("Index not built", icon=":material/error:", color="red")
    elif stale:
        st.badge("Needs rebuild", icon=":material/update:", color="orange")
    else:
        st.badge("Index ready", icon=":material/check_circle:", color="green")

    build_label = "Build index" if not has_index else "Rebuild index"
    if st.button(
        build_label,
        icon=":material/sync:",
        type="primary" if (not has_index or stale) else "secondary",
        width="stretch",
    ):
        try:
            with st.spinner(f"Indexing with {embed_model}..."):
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
        st.toast(st.session_state.pop("build_msg"), icon=":material/check_circle:")
    if "build_warn" in st.session_state:
        st.warning(st.session_state.pop("build_warn"), icon=":material/warning:")

    # Document scope slot (populated right after index loads if multi-PDF)
    scope_slot = st.container()

    # Advanced controls tucked away cleanly
    with st.expander("Advanced settings", icon=":material/tune:"):
        st.checkbox("Show all models in embedding list", key="show_all_models")
        if st.button("Refresh models", icon=":material/refresh:", width="stretch"):
            st.rerun()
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
            "Minimum relevance", 0.0, 1.0, 0.35, 0.05,
            help="Cosine similarity cutoff for semantic matches. Exact keyword (BM25) "
                 "matches still pass. Set to 0% to disable filtering.",
        )

    # Chat actions grouped in one clean row
    msgs = st.session_state.get("messages", [])
    with st.container(horizontal=True):
        if msgs:
            export_md, export_name = _build_export_markdown(msgs, llm_model, embed_model)
            st.download_button(
                "Export",
                export_md,
                file_name=export_name,
                mime="text/markdown",
                icon=":material/download:",
                width="stretch",
            )
        if st.button("Clear chat", icon=":material/delete_sweep:", width="stretch", disabled=not msgs):
            st.session_state.messages = []
            st.rerun()

# ---------- Main area ----------
if not has_index:
    st.title("VaultQA", anchor=False)
    st.space("medium")
    with st.container(border=True):
        st.subheader("Get started", icon=":material/rocket_launch:")
        st.markdown(
            f"No index exists for **{embed_model}** yet.\n\n"
            "1. Upload one or more PDFs in the sidebar.\n"
            "2. Click **Build index**.\n"
            "3. Ask questions and verify answers with exact citations."
        )
    st.stop()

db = get_db(embed_model)
available_sources = indexed_sources(db)
selected_sources = available_sources
if len(available_sources) > 1:
    with scope_slot:
        selected_sources = st.multiselect(
            "Search in documents",
            available_sources,
            default=available_sources,
            help="Limit answers to selected PDFs so unrelated files don't bleed in.",
        )

active_sources = selected_sources if len(selected_sources) < len(available_sources) else None

# Clean, minimal header
doc_count = len(selected_sources)
doc_word = "document" if doc_count == 1 else "documents"
st.title("VaultQA", anchor=False)
st.caption(f"{doc_count} {doc_word} · `{llm_model}`")

if stale:
    st.warning(
        "Your documents changed since this index was built. Click **Rebuild index** in the sidebar.",
        icon=":material/warning:",
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

# Minimalist empty state with clickable starter chips
if not st.session_state.messages:
    st.space("large")
    st.subheader("Ask anything about your documents.", anchor=False, text_alignment="center")
    st.caption(
        "Answers stay grounded in your local PDFs with exact source excerpts.",
        text_alignment="center",
    )
    st.space("small")
    with st.container(horizontal_alignment="center"):
        picked = st.pills(
            "Try asking",
            list(STARTER_QUESTIONS.keys()),
            label_visibility="collapsed",
        )
    if picked:
        st.session_state.pending_question = STARTER_QUESTIONS[picked]
        st.rerun()

# Render conversation history
for m in st.session_state.messages:
    avatar = ":material/auto_awesome:" if m["role"] == "assistant" else None
    with st.chat_message(m["role"], avatar=avatar):
        if m.get("rewritten"):
            st.caption(f":material/search: *{m['rewritten']}*")
        st.markdown(m["content"])
        if m.get("meta"):
            st.caption(m["meta"])
        if m.get("sources"):
            _render_sources(m["sources"], m.get("sources_label", "Sources"))

typed_question = st.chat_input("Ask a question about your documents…", submit_mode="disable")
pending_question = st.session_state.pop("pending_question", None)

if question := (pending_question or typed_question):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    rewritten_display = None
    meta = None
    sources_data = []
    sources_label = "Sources"

    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        try:
            t0 = time.time()

            with st.status(":shimmer[Searching documents…]", type="compact") as status:
                standalone = question
                if use_memory:
                    history = [
                        m for m in st.session_state.messages[:-1]
                        if not m["content"].startswith("Error:")
                    ]
                    standalone = rewrite_question(question, history, llm_model)
                    if standalone != question:
                        rewritten_display = standalone
                        st.caption(f":material/search: Searched for: *{standalone}*")

                stream, matched, rejected = ask(
                    standalone, db, llm_model, k, temperature, num_ctx,
                    min_similarity, use_rerank, sources=active_sources,
                )
                hit_count = len(matched)
                label = (
                    f"Found {hit_count} relevant excerpt{'s' if hit_count != 1 else ''}"
                    if hit_count
                    else "No matching excerpts above cutoff"
                )
                status.update(label=label, state="complete")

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
            st.error(answer, icon=":material/error:")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "rewritten": rewritten_display,
        "meta": meta,
        "sources": sources_data,
        "sources_label": sources_label,
    })
