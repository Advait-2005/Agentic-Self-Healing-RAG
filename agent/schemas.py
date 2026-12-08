from typing import TypedDict
from pydantic import BaseModel, Field


class ChunkGrade(BaseModel):
    """Pre-generation CRAG check: is this retrieved chunk actually useful?"""

    is_relevant: bool = Field(
        description="True if the chunk contains facts, definitions, or context helpful for answering the user's question; False if off-topic or noisy."
    )
    reason: str = Field(
        description="One concise sentence explaining why the chunk passed or failed grading."
    )


class RewrittenQuery(BaseModel):
    """HyDE + Keyword expansion when first-pass retrieval fails."""

    rewritten_query: str = Field(
        description="A sharper, keyword-rich search query to find missing facts in the documents or web."
    )
    hypothetical_passage: str = Field(
        description="A brief 2-sentence hypothetical excerpt (HyDE) written in the style of the ideal source document."
    )


class HallucinationGrade(BaseModel):
    """Self-RAG Critic #1: checks every claim against the retrieved evidence."""

    is_grounded: bool = Field(
        description="True ONLY if every factual claim in the draft answer is directly supported by the provided source chunks."
    )
    unsupported_claims: str = Field(
        description="Specific unsupported or exaggerated statements if is_grounded is False; otherwise 'None'."
    )


class UtilityGrade(BaseModel):
    """Self-RAG Critic #2: checks whether the draft actually answers the question."""

    is_useful: bool = Field(
        description="True if the draft clearly and directly resolves the user's question using available evidence."
    )
    missing_aspects: str = Field(
        description="What part of the user's question was left unanswered if is_useful is False; otherwise 'None'."
    )


class RAGState(TypedDict):
    """Shared state passed across all nodes in the Self-Healing RAG LangGraph."""

    question: str
    search_query: str
    documents: list[dict]
    relevant_docs: list[dict]
    retrieval_attempts: int
    used_web_search: bool
    generation: str
    generation_attempts: int
    is_grounded: bool
    is_useful: bool
    critique_feedback: str
    final_answer: str
    abstained: bool
    trace_log: list[dict]