import os
from typing import TypedDict, Literal, Annotated
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END

from rag.retriever import retrieve
from mem_store.memory_store import save_message, get_history

load_dotenv()

# ── LLM setup ──────────────────────────────────────────────────────────────

def get_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.environ["GROQ_API_KEY"],
        temperature=0.3,
    )


# ── State ──────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    session_id: str
    user_query: str
    mode: Literal["general", "rag"]
    context_chunks: list[dict]
    history: list[dict]
    response: str
    sources: list[str]


# ── Nodes ──────────────────────────────────────────────────────────────────

def classify_intent(state: AgentState) -> AgentState:
    """Decide whether to answer directly or retrieve from documents."""
    llm = get_llm()
    history = get_history(state["session_id"], limit=10)

    classify_prompt = f"""You are a query classifier. Decide how to answer the user's question.
    
    Return ONLY one word — either "rag" or "general".
    
    - Return "rag" if the question could be answered from uploaded documents, assignments, 
      reports, policies, or any specific internal content.
    - Return "general" for common knowledge questions that don't require specific documents
      (e.g. what is Python, explain sorting algorithms, general math).
    
    Conversation history (last few turns):
    {_format_history(history)}
    
    User question: {state["user_query"]}
    
    Answer (one word only):"""

    result = llm.invoke([HumanMessage(content=classify_prompt)])
    mode_raw = result.content.strip().lower()
    mode: Literal["general", "rag"] = "rag" if "rag" in mode_raw else "general"

    return {**state, "mode": mode, "history": history}


def rag_node(state: AgentState) -> AgentState:
    """Retrieve relevant chunks from the vector store."""
    chunks = retrieve(state["user_query"], k=4)
    return {**state, "context_chunks": chunks}


def generate_response(state: AgentState) -> AgentState:
    """Generate the final answer using LLM, with or without RAG context."""
    llm = get_llm()
    messages = []

    if state["mode"] == "rag" and state.get("context_chunks"):
        context_text = "\n\n".join(
            f"[Source: {c['source']}]\n{c['content']}"
            for c in state["context_chunks"]
        )
        system_prompt = f"""You are a helpful enterprise assistant. Answer the user's question 
using ONLY the context below. If the context doesn't contain the answer, say so clearly.
Do not make up information.

Context:
{context_text}"""
        sources = list({c["source"] for c in state["context_chunks"]})
    elif state["mode"] == "rag":
        # RAG mode but no index / no results
        system_prompt = (
            "You are a helpful assistant. No enterprise documents are available right now. "
            "Let the user know and answer as best you can from general knowledge."
        )
        sources = []
    else:
        system_prompt = (
            "You are a helpful, knowledgeable assistant. Answer clearly and concisely."
        )
        sources = []

    messages.append(SystemMessage(content=system_prompt))

    # Add conversation history
    for turn in state["history"]:
        if turn["role"] == "user":
            messages.append(HumanMessage(content=turn["content"]))
        else:
            messages.append(AIMessage(content=turn["content"]))

    messages.append(HumanMessage(content=state["user_query"]))

    result = llm.invoke(messages)
    response_text = result.content.strip()

    # Persist to memory
    save_message(state["session_id"], "user", state["user_query"], state["mode"])
    save_message(state["session_id"], "assistant", response_text, state["mode"])

    return {**state, "response": response_text, "sources": sources}


# ── Routing ────────────────────────────────────────────────────────────────

def route_after_classify(state: AgentState) -> Literal["rag_node", "generate_response"]:
    return "rag_node" if state["mode"] == "rag" else "generate_response"


# ── Build Graph ────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify_intent", classify_intent)
    graph.add_node("rag_node", rag_node)
    graph.add_node("generate_response", generate_response)

    graph.set_entry_point("classify_intent")
    graph.add_conditional_edges("classify_intent", route_after_classify)
    graph.add_edge("rag_node", "generate_response")
    graph.add_edge("generate_response", END)

    return graph.compile()


# ── Public API ─────────────────────────────────────────────────────────────

_graph = None

def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_agent(session_id: str, user_query: str) -> dict:
    """
    Run the agent and return:
    {
        "response": str,
        "mode": "general" | "rag",
        "sources": list[str]
    }
    """
    graph = get_graph()
    initial_state: AgentState = {
        "session_id": session_id,
        "user_query": user_query,
        "mode": "general",
        "context_chunks": [],
        "history": [],
        "response": "",
        "sources": [],
    }
    final_state = graph.invoke(initial_state)
    return {
        "response": final_state["response"],
        "mode": final_state["mode"],
        "sources": final_state["sources"],
    }


# ── Helpers ────────────────────────────────────────────────────────────────

def _format_history(history: list[dict]) -> str:
    if not history:
        return "(no prior conversation)"
    return "\n".join(f"{t['role'].capitalize()}: {t['content']}" for t in history[-6:])
