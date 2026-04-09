"""
app.py
──────
Streamlit UI for the RAG Document QA Chatbot.

Run locally:
    streamlit run app.py

Features:
  - Upload PDF / TXT / DOCX files
  - Ask questions in natural language
  - Multi-turn conversation with memory
  - Source citation display
  - Clear chat / reset session
"""

import os
import streamlit as st
from typing import Optional

from langchain.chains import ConversationalRetrievalChain
from langchain_community.vectorstores import FAISS

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="RAG Document QA",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local imports ─────────────────────────────────────────────────────────────
from src.config import settings
from src.document_loader import load_from_bytes, split_documents
from src.vector_store import (
    build_vectorstore,
    save_vectorstore,
    load_vectorstore,
    add_documents,
    get_retriever,
)
from src.rag_pipeline import build_rag_chain, ask, clear_memory
from src.utils import compute_file_hash, format_sources, chunk_stats


# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Chat bubbles */
    .user-bubble {
        background: #1e3a5f;
        color: white;
        padding: 10px 16px;
        border-radius: 18px 18px 4px 18px;
        margin: 6px 0;
        max-width: 75%;
        float: right;
        clear: both;
    }
    .assistant-bubble {
        background: #f0f2f6;
        color: #1a1a1a;
        padding: 10px 16px;
        border-radius: 18px 18px 18px 4px;
        margin: 6px 0;
        max-width: 80%;
        float: left;
        clear: both;
    }
    .source-box {
        background: #fafafa;
        border-left: 3px solid #1e3a5f;
        padding: 8px 12px;
        margin-top: 8px;
        font-size: 0.85rem;
        border-radius: 0 8px 8px 0;
    }
    .stat-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 12px;
        text-align: center;
    }
    .clearfix::after { content: ""; display: table; clear: both; }
</style>
""", unsafe_allow_html=True)


# ── Session State Initialisation ──────────────────────────────────────────────
def init_session():
    defaults = {
        "messages": [],           # [{role, content, sources}]
        "vectorstore": None,      # FAISS instance
        "chain": None,            # ConversationalRetrievalChain
        "uploaded_hashes": set(), # Prevent duplicate processing
        "processed_files": [],    # Display names of indexed files
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/ios-filled/100/1e3a5f/books.png", width=60)
    st.title("RAG Document QA")
    st.caption("Powered by LangChain · FAISS · HuggingFace")
    st.divider()

    # ── LLM Provider display ──────────────────────────────────────────────────
    provider_label = {
        "openai": "🟢 OpenAI GPT",
        "gemini": "🔵 Google Gemini",
    }.get(settings.llm_provider, f"⚪ {settings.llm_provider}")
    st.info(f"**LLM:** {provider_label}")

    st.divider()

    # ── File Uploader ─────────────────────────────────────────────────────────
    st.subheader("📁 Upload Documents")
    uploaded_files = st.file_uploader(
        "Supports PDF, TXT, DOCX, MD",
        type=["pdf", "txt", "docx", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("⚡ Index Documents", type="primary", use_container_width=True):
            new_chunks = []
            skipped = 0

            progress = st.progress(0, text="Processing files…")

            for i, uploaded_file in enumerate(uploaded_files):
                file_bytes = uploaded_file.read()
                file_hash = compute_file_hash(file_bytes)

                if file_hash in st.session_state.uploaded_hashes:
                    skipped += 1
                    continue

                try:
                    docs = load_from_bytes(file_bytes, uploaded_file.name)
                    chunks = split_documents(docs)
                    new_chunks.extend(chunks)
                    st.session_state.uploaded_hashes.add(file_hash)
                    st.session_state.processed_files.append(uploaded_file.name)
                except Exception as e:
                    st.error(f"Failed to load {uploaded_file.name}: {e}")

                progress.progress((i + 1) / len(uploaded_files))

            if new_chunks:
                with st.spinner("Building vector index…"):
                    if st.session_state.vectorstore is None:
                        vs = build_vectorstore(new_chunks)
                    else:
                        vs = add_documents(
                            st.session_state.vectorstore,
                            new_chunks,
                            save=True,
                        )
                    save_vectorstore(vs)
                    st.session_state.vectorstore = vs
                    retriever = get_retriever(vs)
                    st.session_state.chain = build_rag_chain(retriever)

                stats = chunk_stats(new_chunks)
                st.success(
                    f"✅ Indexed **{stats['total_chunks']}** chunks "
                    f"from **{stats['unique_sources']}** file(s)."
                )
                if skipped:
                    st.info(f"Skipped {skipped} duplicate file(s).")
            elif skipped:
                st.warning("All selected files were already indexed.")

            progress.empty()

    # ── Indexed files list ────────────────────────────────────────────────────
    if st.session_state.processed_files:
        st.divider()
        st.subheader("📄 Indexed Files")
        for fname in st.session_state.processed_files:
            st.markdown(f"- `{fname}`")

    # ── Reset ─────────────────────────────────────────────────────────────────
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            if st.session_state.chain:
                clear_memory(st.session_state.chain)
            st.rerun()
    with col2:
        if st.button("♻️ Reset All", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

    st.divider()
    st.caption("Built by Mirthiya Vijayaraghavan · [GitHub](https://github.com/mirthiya)")


# ── Main Chat Area ────────────────────────────────────────────────────────────
st.title("📚 RAG Document QA Chatbot")
st.caption("Upload documents in the sidebar, then ask anything about them.")

# ── Welcome / empty state ─────────────────────────────────────────────────────
if not st.session_state.chain:
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px; color: #888;">
        <div style="font-size:4rem;">📂</div>
        <h3 style="color:#1e3a5f;">No documents indexed yet</h3>
        <p>Upload one or more PDF / TXT / DOCX files in the sidebar<br>
        and click <strong>Index Documents</strong> to get started.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Render chat history ───────────────────────────────────────────────────────
chat_container = st.container()

with chat_container:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📎 View Sources", expanded=False):
                    for src in msg["sources"]:
                        st.markdown(
                            f"**`{src['source']}`**"
                            + (f" — page {src['page']}" if src.get("page") != "" else "")
                        )
                        if src.get("preview"):
                            st.caption(src["preview"] + "…")

# ── Chat input ────────────────────────────────────────────────────────────────
if question := st.chat_input("Ask a question about your documents…"):
    # Render user message
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # Run RAG chain
    with st.chat_message("assistant"):
        with st.spinner("Searching documents…"):
            try:
                answer, sources = ask(st.session_state.chain, question)
            except Exception as e:
                answer = f"⚠️ An error occurred: {e}"
                sources = []

        st.markdown(answer)

        if sources:
            with st.expander("📎 View Sources", expanded=False):
                for src in sources:
                    st.markdown(
                        f"**`{src['source']}`**"
                        + (f" — page {src['page']}" if src.get("page") != "" else "")
                    )
                    if src.get("preview"):
                        st.caption(src["preview"] + "…")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
