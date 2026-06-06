from langchain_community.document_loaders import Docx2txtLoader
import os
from pathlib import Path

from langchain_community.document_loaders import (
    UnstructuredFileLoader,
    PyPDFLoader,
    TextLoader,
)
# from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

DOCS_DIR = Path(__file__).parent.parent / "data" / "documents"
INDEX_DIR = Path(__file__).parent.parent / "data" / "faiss_index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_documents(docs_dir: Path = DOCS_DIR):
    docs = []
    for path in docs_dir.iterdir():
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(str(path))
            elif suffix in (".txt", ".md"):
                loader = TextLoader(str(path), encoding="utf-8")
            elif suffix == ".docx":
                loader = Docx2txtLoader(str(path))
            else:
                loader = UnstructuredFileLoader(str(path))
        except Exception as e:
            print(f"[RAG] Could not load {path.name}: {e}")
    return docs


def build_index(docs_dir: Path = DOCS_DIR, index_dir: Path = INDEX_DIR):
    print("[RAG] Loading documents...")
    raw_docs = load_documents(docs_dir)
    if not raw_docs:
        print("[RAG] No documents found — index not built.")
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    chunks = splitter.split_documents(raw_docs)
    print(f"[RAG] {len(raw_docs)} docs → {len(chunks)} chunks")

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))
    print(f"[RAG] Index saved to {index_dir}")
    return vectorstore


def load_index(index_dir: Path = INDEX_DIR):
    if not (index_dir / "index.faiss").exists():
        return None
    embeddings = get_embeddings()
    return FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)


if __name__ == "__main__":
    build_index()
