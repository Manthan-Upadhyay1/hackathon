# Intelligent Multi-Mode Conversational AI Agent

A two-mode chatbot built with **LangGraph**, **Groq**, **FAISS**, and **Streamlit**.

## Modes

| Mode | Trigger | Tools used |
|------|---------|------------|
| **General** | General knowledge, coding, explanations | LLM only |
| **RAG** | Questions about uploaded enterprise documents | FAISS + LangChain + LLM |

Routing is done automatically by an LLM-based intent classifier.

---

## Project Structure

```
chatbot/
├── app.py                   # Streamlit entry point
├── requirements.txt
├── .env.example
├── agent/
│   └── graph.py             # LangGraph agent + routing
├── rag/
│   ├── ingest.py            # Document loading + FAISS index builder
│   └── retriever.py         # Vector similarity search
├── memory/
│   └── memory_store.py      # SQLite conversation memory
└── data/
    ├── documents/           # Drop your documents here
    └── faiss_index/         # Auto-created on first index build
```

---

## Setup

### 1. Clone and install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your Groq API key
# Get one free at https://console.groq.com
```

### 3. (Optional) Pre-build the RAG index from CLI

```bash
python rag/ingest.py
```

Or upload documents and build from the Streamlit sidebar.

### 4. Run the app

```bash
streamlit run app.py
```

---

## How it works

1. User sends a message
2. **LangGraph classify_intent node** asks the LLM: *"general or rag?"*
3. If `rag` → **rag_node** retrieves top-4 chunks from FAISS
4. **generate_response node** calls Groq with the appropriate system prompt and conversation history
5. Response + mode badge + sources are shown in the UI
6. Both turns are persisted to SQLite for multi-turn context

---

## Adding Your Own Documents

1. Drop PDFs, TXTs, or Markdown files into `data/documents/`
2. Run `python rag/ingest.py` or use the sidebar uploader in the app
3. The FAISS index is rebuilt and reloaded automatically

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| UI | Streamlit |
| Agent framework | LangGraph |
| LLM | Groq (Llama 3 8B Instruct) |
| Embeddings | BAAI/bge-small-en-v1.5 (HuggingFace) |
| Vector DB | FAISS |
| RAG framework | LangChain |
| Memory | SQLite |
| Document parsing | Unstructured + PyPDF |
