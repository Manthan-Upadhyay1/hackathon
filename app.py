import sys
import os
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import streamlit as st
from dotenv import load_dotenv

from mem_store.memory_store import init_db, new_session_id, clear_session, get_history
from agent.graph import run_agent
from rag.ingest import build_index, DOCS_DIR
from rag.retriever import reload_index

load_dotenv()
init_db()

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state ──────────────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = new_session_id()
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    st.markdown("### 🗂 Document Index")
    uploaded_files = st.file_uploader(
        "Upload documents for RAG",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        saved = []
        for f in uploaded_files:
            dest = DOCS_DIR / f.name
            dest.write_bytes(f.read())
            saved.append(f.name)

        if st.button("📦 Build Index", use_container_width=True):
            with st.spinner("Building FAISS index..."):
                vs = build_index()
                reload_index()
            if vs:
                st.success(f"Index built from {len(saved)} file(s)!")
            else:
                st.error("No documents could be loaded.")

    st.markdown("---")

    doc_count = len(list(DOCS_DIR.glob("*"))) if DOCS_DIR.exists() else 0
    st.markdown(f"**Documents indexed:** {doc_count}")

    st.markdown("---")
    st.markdown("### 💬 Session")
    st.caption(f"ID: `{st.session_state.session_id[:8]}…`")

    if st.button("🗑 Clear Chat", use_container_width=True):
        clear_session(st.session_state.session_id)
        st.session_state.session_id = new_session_id()
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("### About")
    st.markdown(
        "Two-mode conversational AI agent:\n\n"
        "- **General** — LLM answers directly\n"
        "- **RAG** — retrieves from your documents\n\n"
        "Built with LangGraph · FAISS · Groq"
    )

# ── Main chat area ─────────────────────────────────────────────────────────
st.title("🤖 Intelligent AI Agent")
st.caption("Ask anything — the agent decides whether to answer from its knowledge or your documents.")

MODE_COLORS = {
    "general": ("🧠", "General", "#4CAF50"),
    "rag": ("📄", "RAG", "#2196F3"),
}

# Render existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("mode"):
            icon, label, color = MODE_COLORS.get(msg["mode"], ("", msg["mode"], "#888"))
            st.markdown(
                f'<span style="font-size:12px;color:{color};font-weight:600">'
                f'{icon} {label} mode</span>',
                unsafe_allow_html=True,
            )
        if msg.get("sources"):
            with st.expander("📚 Sources"):
                for src in msg["sources"]:
                    st.markdown(f"- `{Path(src).name}`")

# Chat input
if prompt := st.chat_input("Ask a question..."):
    # Render user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = run_agent(st.session_state.session_id, prompt)

        response = result["response"]
        mode = result["mode"]
        sources = result["sources"]

        st.markdown(response)

        icon, label, color = MODE_COLORS.get(mode, ("", mode, "#888"))
        st.markdown(
            f'<span style="font-size:12px;color:{color};font-weight:600">'
            f'{icon} {label} mode</span>',
            unsafe_allow_html=True,
        )

        if sources:
            with st.expander("📚 Sources"):
                for src in sources:
                    st.markdown(f"- `{Path(src).name}`")

    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "mode": mode,
        "sources": sources,
    })
