from langgraph.graph import END
from agent.graph import (
    route_after_critique,
    route_after_grading,
    route_after_web_search,
)
from agent.retriever import SAMPLE_DOCUMENTS, _tokenize, split_documents


def test_tokenizer_preserves_technical_codes():
    tokens = _tokenize("Gateway raised ERR_RATE_429 under ISO-10993-5 protocol.")
    assert "err_rate_429" in tokens
    assert "iso-10993-5" in tokens


def test_split_documents_preserves_metadata():
    chunks = split_documents(SAMPLE_DOCUMENTS, chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= len(SAMPLE_DOCUMENTS)
    for chunk in chunks:
        assert "source" in chunk.metadata
        assert "page" in chunk.metadata


def test_route_after_grading_healing_escalation():
    # 1. Relevant docs found -> proceed straight to generation
    assert route_after_grading({"relevant_docs": [{"id": "1"}]}) == "generate"

    # 2. First retrieval missed -> trigger HyDE query rewrite
    assert (
        route_after_grading({"relevant_docs": [], "retrieval_attempts": 1})
        == "rewrite_query"
    )

    # 3. Second retrieval also missed -> escalate to live web search
    assert (
        route_after_grading(
            {"relevant_docs": [], "retrieval_attempts": 2, "used_web_search": False}
        )
        == "web_search"
    )

    # 4. Already searched web and still nothing -> abstain honestly
    assert (
        route_after_grading(
            {"relevant_docs": [], "retrieval_attempts": 2, "used_web_search": True}
        )
        == "abstain"
    )


def test_route_after_web_search():
    assert route_after_web_search({"relevant_docs": [{"id": "web_1"}]}) == "generate"
    assert route_after_web_search({"relevant_docs": []}) == "abstain"


def test_route_after_critique_loop_and_exit():
    # Passed both Self-RAG checks -> finish
    assert route_after_critique({"is_grounded": True, "is_useful": True}) == END

    # Failed first pass -> regenerate with critic feedback
    assert (
        route_after_critique(
            {"is_grounded": False, "is_useful": True, "generation_attempts": 1}
        )
        == "generate"
    )

    # Failed second pass -> abstain rather than looping infinitely
    assert (
        route_after_critique(
            {"is_grounded": False, "is_useful": False, "generation_attempts": 2}
        )
        == "abstain"
    )