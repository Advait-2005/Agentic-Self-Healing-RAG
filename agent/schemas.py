from typing import Literal, TypedDict
from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """Classifies the user's turn into chitchat, follow-up refinement, or knowledge retrieval."""

    intent: Literal["chitchat", "follow_up_refine", "knowledge_rag"] = Field(
        description=(
            "'chitchat' for greetings, thanks, farewells, or questions about what this app can do; "
            "'follow_up_refine' when the user asks to simplify, summarize, reformat, or elaborate on the assistant's previous answer without needing new external facts; "
            "'knowledge_rag' for factual, technical, document, or web-lookup questions (including follow-ups asking for new facts about a prior topic)."
        )
    )
    standalone_query: str = Field(
        description=(
            "If intent is 'knowledge_rag', rewrite the user's message into a self-contained search query resolving pronouns ('it', 'that', 'the second one') using chat history. Otherwise keep the original message."
        )
    )
    reason: str = Field(description="Concise one-sentence explanation of the routing decision.")


class ChunkGrade(BaseModel):
    """Structured relevance grade for a single retrieved chunk."""

    chunk_index: int = Field(description="0-based index of the chunk being graded.")
    is_relevant: bool = Field(
        description="True only if the chunk contains concrete facts useful for answering the user's question."
    )
    reason: str = Field(description="One concise sentence explaining why this chunk is relevant or noisy.")


class BatchChunkGrades(BaseModel):
    """Batched relevance grades for all retrieved candidate chunks."""

    grades: list[ChunkGrade]


class SelfCritique(BaseModel):
    """Dual Self-RAG verification gate checking groundedness and answer utility."""

    is_grounded: bool = Field(
        description="True if every factual claim in the draft answer is strictly supported by the verified context chunks."
    )
    is_useful: bool = Field(
        description="True if the draft answer directly and clearly answers the user's question."
    )
    feedback: str = Field(
        description="Specific correction instructions if either check fails, or 'Verified' if both pass."
    )


class RAGState(TypedDict):
    question: str
    search_query: str
    chat_history: list[dict]
    intent: str
    last_sources: list[dict]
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