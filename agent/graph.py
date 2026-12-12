import time
import uuid
from functools import partial
from langgraph.graph import END, START, StateGraph
from agent.config import configure_langsmith
from agent.nodes import (
    abstain_node,
    conversational_node,
    generate_node,
    grade_documents_node,
    intent_router_node,
    retrieve_node,
    rewrite_query_node,
    self_critique_node,
    web_search_node,
)
from agent.retriever import HybridRetriever
from agent.schemas import RAGState


def route_by_intent(state: RAGState) -> str:
    """Directs greetings and follow-up refinements to conversational_node, and factual queries to RAG."""
    intent = state.get("intent", "knowledge_rag")
    if intent in ("chitchat", "follow_up_refine"):
        return "conversational"
    return "retrieve"


def route_after_grading(state: RAGState) -> str:
    if state.get("relevant_docs"):
        return "generate"
    if state.get("retrieval_attempts", 0) < 2:
        return "rewrite_query"
    if not state.get("used_web_search", False):
        return "web_search"
    return "abstain"


def route_after_web_search(state: RAGState) -> str:
    if state.get("relevant_docs"):
        return "generate"
    return "abstain"


def route_after_critique(state: RAGState) -> str:
    if state.get("is_grounded") and state.get("is_useful"):
        return END
    if state.get("generation_attempts", 0) < 2:
        return "generate"
    return "abstain"


def build_rag_graph(retriever: HybridRetriever):
    workflow = StateGraph(RAGState)

    workflow.add_node("intent_router", intent_router_node)
    workflow.add_node("conversational", conversational_node)
    workflow.add_node("retrieve", partial(retrieve_node, retriever=retriever))
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("self_critique", self_critique_node)
    workflow.add_node("abstain", abstain_node)

    workflow.add_edge(START, "intent_router")

    workflow.add_conditional_edges(
        "intent_router",
        route_by_intent,
        {
            "conversational": "conversational",
            "retrieve": "retrieve",
        },
    )

    workflow.add_edge("conversational", END)
    workflow.add_edge("retrieve", "grade_documents")

    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "web_search": "web_search",
            "abstain": "abstain",
        },
    )

    workflow.add_edge("rewrite_query", "retrieve")

    workflow.add_conditional_edges(
        "web_search",
        route_after_web_search,
        {
            "generate": "generate",
            "abstain": "abstain",
        },
    )

    workflow.add_edge("generate", "self_critique")

    workflow.add_conditional_edges(
        "self_critique",
        route_after_critique,
        {
            END: END,
            "generate": "generate",
            "abstain": "abstain",
        },
    )

    workflow.add_edge("abstain", END)
    return workflow.compile()


def run_rag_pipeline(
    graph,
    question: str,
    chat_history: list[dict] | None = None,
    last_sources: list[dict] | None = None,
    run_tag: str = "interactive",
) -> dict:
    configure_langsmith()
    run_id = uuid.uuid4()

    initial_state: RAGState = {
        "question": question.strip(),
        "search_query": question.strip(),
        "chat_history": list(chat_history or []),
        "intent": "knowledge_rag",
        "last_sources": list(last_sources or []),
        "documents": [],
        "relevant_docs": [],
        "retrieval_attempts": 0,
        "used_web_search": False,
        "generation": "",
        "generation_attempts": 0,
        "is_grounded": False,
        "is_useful": False,
        "critique_feedback": "",
        "final_answer": "",
        "abstained": False,
        "trace_log": [],
    }

    start_ts = time.perf_counter()
    result = graph.invoke(
        initial_state,
        config={
            "run_id": run_id,
            "run_name": "Hybrid-Self-CRAG-Pipeline",
            "tags": ["self-crag", run_tag],
            "metadata": {
                "question": question.strip(),
                "history_turns": len(chat_history or []),
            },
        },
    )
    elapsed_sec = round(time.perf_counter() - start_ts, 2)

    result["langsmith_run_id"] = str(run_id)
    result["latency_sec"] = elapsed_sec
    return result