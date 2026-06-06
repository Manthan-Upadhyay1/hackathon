import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from dotenv import load_dotenv

from mem_store.memory_store import init_db, new_session_id, clear_session, get_history
from agent.graph import run_agent
from rag.ingest import build_index, DOCS_DIR
from rag.retriever import reload_index

load_dotenv()
init_db()

st.set_page_config(
    page_title="AI Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Main background ── */
.stApp {
    background-color: #0F172A;
    color: #F8FAFC;
}

/* ── All text ── */
.stApp, .stApp p, .stApp span, .stApp label, .stApp div {
    color: #F8FAFC;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #1E293B;
    border-right: 1px solid #312E81;
}
[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}
[data-testid="stSidebar"] .stButton > button {
    background-color: #8B5CF6 !important;
    color: #F8FAFC !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: background 0.2s;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #7C3AED !important;
}
[data-testid="stSidebar"] hr {
    border-color: #312E81 !important;
}

/* ── Header ── */
.main-header {
    background: linear-gradient(135deg, #312E81 0%, #1E1B4B 60%, #0F172A 100%);
    padding: 22px 28px;
    border-radius: 16px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 16px;
    border: 1px solid #8B5CF6;
    box-shadow: 0 0 24px rgba(139,92,246,0.2);
}
.main-header h1 {
    color: #F8FAFC !important;
    margin: 0 !important;
    font-size: 26px !important;
    font-weight: 700 !important;
}
.main-header p {
    color: #A5B4FC !important;
    margin: 4px 0 0 0 !important;
    font-size: 14px !important;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    border-radius: 14px;
    margin-bottom: 10px;
    border: 1px solid #312E81;
}

/* User message */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: #1E293B !important;
    border-left: 4px solid #8B5CF6;
}

/* Assistant message */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background-color: #312E81 !important;
    border-left: 4px solid #A5B4FC;
}

/* ── Message text ── */
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessage"] div {
    color: #F8FAFC !important;
}

/* ── Chat input ── */
[data-testid="stChatInput"] textarea {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1.5px solid #312E81 !important;
    border-radius: 12px !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #8B5CF6 !important;
    box-shadow: 0 0 0 3px rgba(139,92,246,0.2) !important;
}
.stChatInput {
    background-color: #1E293B !important;
    border: 1.5px solid #312E81 !important;
    border-radius: 12px !important;
}

/* ── Mode badges ── */
.mode-badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    margin-top: 6px;
    letter-spacing: 0.4px;
}
.mode-general {
    background: #1E1B4B;
    color: #A5B4FC;
    border: 1px solid #4C1D95;
}
.mode-rag {
    background: #2E1065;
    color: #DDD6FE;
    border: 1px solid #8B5CF6;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background-color: #1E293B !important;
    border: 1px solid #312E81 !important;
    border-radius: 10px !important;
    color: #F8FAFC !important;
}
[data-testid="stExpander"] * {
    color: #F8FAFC !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background-color: #1E293B !important;
    border: 2px dashed #8B5CF6 !important;
    border-radius: 10px !important;
}

/* ── Success / error ── */
.stSuccess {
    background-color: #052e16 !important;
    border-left: 4px solid #4ade80 !important;
    border-radius: 8px !important;
    color: #bbf7d0 !important;
}
.stError {
    background-color: #2d0a0a !important;
    border-left: 4px solid #f87171 !important;
    border-radius: 8px !important;
    color: #fecaca !important;
}

/* ── Spinner ── */
.stSpinner > div {
    border-top-color: #8B5CF6 !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0F172A; }
::-webkit-scrollbar-thumb { background: #312E81; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #8B5CF6; }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = new_session_id()
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 AI Agent")
    st.markdown("---")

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
    st.markdown(
        "**Modes:**\n\n"
        "🧠 **General** — LLM answers directly\n\n"
        "📄 **RAG** — retrieves from your documents\n\n"
        "---\n\n"
        "Built with LangGraph · FAISS · Groq"
    )

# ── Header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <div style="font-size:42px">🤖</div>
    <div>
        <h1>Query Mind</h1>
        <p>Powered by LangGraph · FAISS · Groq · BGE Embeddings</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Render existing messages ───────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("mode"):
            if msg["mode"] == "rag":
                st.markdown('<span class="mode-badge mode-rag">📄 RAG mode</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="mode-badge mode-general">🧠 General mode</span>', unsafe_allow_html=True)
        if msg.get("sources"):
            with st.expander("📚 Sources"):
                for src in msg["sources"]:
                    st.markdown(f"- `{Path(src).name}`")

# ── Chat input ─────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask me anything..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = run_agent(st.session_state.session_id, prompt)

        response = result["response"]
        mode = result["mode"]
        sources = result["sources"]

        st.markdown(response)

        if mode == "rag":
            st.markdown('<span class="mode-badge mode-rag">📄 RAG mode</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="mode-badge mode-general">🧠 General mode</span>', unsafe_allow_html=True)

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