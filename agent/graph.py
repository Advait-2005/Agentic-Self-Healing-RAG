from functools import partial
from langgraph.graph import END, START, StateGraph
from agent.nodes import (
    abstain_node,
    generate_node,
    grade_documents_node,
    retrieve_node,
    rewrite_query_node,
    self_critique_node,
    web_search_node,
)
from agent.retriever import HybridRetriever
from agent.schemas import RAGState


def route_after_grading(state: RAGState) -> str:
    """Decides whether to generate, rewrite the query, fall back to web search, or abstain."""
    if state.get("relevant_docs"):
        return "generate"
    if state.get("retrieval_attempts", 0) < 2:
        return "rewrite_query"
    if not state.get("used_web_search", False):
        return "web_search"
    return "abstain"


def route_after_web_search(state: RAGState) -> str:
    """Generates an answer if DuckDuckGo found evidence; otherwise abstains honestly."""
    if state.get("relevant_docs"):
        return "generate"
    return "abstain"


def route_after_critique(state: RAGState) -> str:
    """Approves verified answers, triggers 1 self-healing rewrite, or abstains if still ungrounded."""
    if state.get("is_grounded") and state.get("is_useful"):
        return END
    if state.get("generation_attempts", 0) < 2:
        return "generate"
    return "abstain"


def build_rag_graph(retriever: HybridRetriever):
    """Compiles the cyclical Hybrid Self-Corrective RAG LangGraph."""
    workflow = StateGraph(RAGState)

    # Register all 7 nodes
    workflow.add_node("retrieve", partial(retrieve_node, retriever=retriever))
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("self_critique", self_critique_node)
    workflow.add_node("abstain", abstain_node)

    # Wire edges & self-healing decision gates
    workflow.add_edge(START, "retrieve")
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


def run_rag_pipeline(graph, question: str) -> dict:
    """Executes the Self-Healing RAG workflow cleanly from a fresh initial state."""
    initial_state: RAGState = {
        "question": question.strip(),
        "search_query": question.strip(),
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
    return graph.invoke(initial_state)