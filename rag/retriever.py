from pathlib import Path
from .ingest import load_index

_vectorstore = None


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = load_index()
    return _vectorstore


def retrieve(query: str, k: int = 4) -> list[dict]:
    """Return top-k relevant chunks with metadata."""
    vs = _get_vectorstore()
    if vs is None:
        return []
    results = vs.similarity_search_with_score(query, k=k)
    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "score": float(score),
        }
        for doc, score in results
    ]


def reload_index():
    """Force reload after new documents are ingested."""
    global _vectorstore
    _vectorstore = load_index()
