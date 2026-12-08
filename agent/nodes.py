import time
from ddgs import DDGS
from pydantic import BaseModel, Field
from agent.config import get_llm, logger
from agent.retriever import HybridRetriever
from agent.schemas import (
    ChunkGrade,
    HallucinationGrade,
    RAGState,
    RewrittenQuery,
    UtilityGrade,
)


class BatchChunkGrades(BaseModel):
    """Grades all retrieved chunks in a single LLM call to save free-tier quota."""

    grades: list[ChunkGrade] = Field(
        description="One ChunkGrade object per retrieved chunk, in the exact same order."
    )


# NODE 1: Hybrid Retriever (ChromaDB Vector + BM25)
def retrieve_node(state: RAGState, retriever: HybridRetriever) -> dict:
    attempt = state.get("retrieval_attempts", 0) + 1
    query = state.get("search_query") or state["question"]
    trace = list(state.get("trace_log") or [])

    logger.info(f"[Retriever | Attempt {attempt}] Searching local docs for: '{query}'")
    docs = retriever.search(query, top_k=4)

    trace.append(
        {
            "step": f"Hybrid Retrieval (Pass #{attempt})",
            "status": "info",
            "detail": f"Retrieved {len(docs)} candidate chunks for query: '{query}'",
        }
    )
    return {
        "documents": docs,
        "retrieval_attempts": attempt,
        "trace_log": trace,
    }


# NODE 2: Pre-Generation CRAG Chunk Grader
def grade_documents_node(state: RAGState) -> dict:
    question = state["question"]
    docs = state.get("documents") or []
    trace = list(state.get("trace_log") or [])

    if not docs:
        trace.append(
            {
                "step": "CRAG Chunk Grader",
                "status": "warning",
                "detail": "No candidate chunks returned from local index.",
            }
        )
        return {"relevant_docs": [], "trace_log": trace}

    logger.info(f"[CRAG Grader] Evaluating {len(docs)} retrieved chunks...")
    grader_llm = get_llm(temperature=0.0).with_structured_output(BatchChunkGrades)

    formatted_chunks = "\n\n".join(
        [
            f"Chunk {i + 1} (Source: {d['source']}, Page {d['page']}):\n{d['content']}"
            for i, d in enumerate(docs)
        ]
    )

    prompt = f"""
    You are a strict Corrective-RAG (CRAG) retrieval grader.
    User Question: "{question}"

    Evaluate each of the {len(docs)} retrieved chunks below.
    Mark `is_relevant=True` ONLY if the chunk contains concrete facts, definitions, numbers, or context useful for answering the question.
    Mark `is_relevant=False` if the chunk is about a different topic or does not help answer the question.
    Return exactly {len(docs)} grades in the exact same order.

    {formatted_chunks}
    """
    result = grader_llm.invoke(prompt)

    relevant_docs = []
    passed_count = 0
    for idx, doc in enumerate(docs):
        grade = (
            result.grades[idx]
            if idx < len(result.grades)
            else ChunkGrade(is_relevant=False, reason="No grade returned.")
        )
        enriched = {**doc, "grade_reason": grade.reason}
        if grade.is_relevant:
            passed_count += 1
            relevant_docs.append(enriched)

    status = "success" if passed_count > 0 else "warning"
    trace.append(
        {
            "step": "CRAG Chunk Grader",
            "status": status,
            "detail": f"Kept {passed_count}/{len(docs)} relevant chunks; stripped {len(docs) - passed_count} noisy chunks.",
        }
    )
    logger.info(f"[CRAG Grader] Kept {passed_count}/{len(docs)} relevant chunks.")
    return {"relevant_docs": relevant_docs, "trace_log": trace}


# NODE 3: Query Rewriter (HyDE + Keyword Expansion)
def rewrite_query_node(state: RAGState) -> dict:
    question = state["question"]
    trace = list(state.get("trace_log") or [])
    logger.info("[Query Rewriter] Local retrieval missed — generating HyDE + keyword rewrite...")

    rewriter_llm = get_llm(temperature=0.2).with_structured_output(RewrittenQuery)
    prompt = f"""
    The initial document search failed to find relevant chunks for this question:
    "{question}"

    Rewrite the query using sharper domain keywords AND write a brief 2-sentence hypothetical document excerpt (HyDE)
    containing the kind of terminology a technical document would use to answer this question.
    """
    rewritten = rewriter_llm.invoke(prompt)
    combined_search = f"{rewritten.rewritten_query} {rewritten.hypothetical_passage}"

    trace.append(
        {
            "step": "Self-Heal: HyDE Query Rewrite",
            "status": "healing",
            "detail": f"Rewrote search query to: '{rewritten.rewritten_query}'",
        }
    )
    return {"search_query": combined_search, "trace_log": trace}


# NODE 4: Live Web Search Fallback (DuckDuckGo)
def web_search_node(state: RAGState) -> dict:
    question = state["question"]
    trace = list(state.get("trace_log") or [])
    logger.info(f"[Web Fallback] Local docs lacked evidence — searching live web for: '{question}'")

    web_docs = []
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(question, max_results=4))
        for idx, r in enumerate(results, start=1):
            title = r.get("title", f"Web Source {idx}")
            body = r.get("body", "").strip()
            href = r.get("href", "")
            if body:
                web_docs.append(
                    {
                        "id": f"web_{idx}",
                        "content": f"{title}: {body}",
                        "source": href or title,
                        "page": 1,
                        "rrf_score": 1.0,
                        "matched_by": "Live Web Search (DuckDuckGo)",
                        "grade_reason": "Retrieved via live web fallback.",
                    }
                )
    except Exception as e:
        logger.warning(f"[Web Fallback] Search error: {e}")

    status = "healing" if web_docs else "warning"
    trace.append(
        {
            "step": "Self-Heal: Live Web Fallback",
            "status": status,
            "detail": f"Fetched {len(web_docs)} live web sources via DuckDuckGo."
            if web_docs
            else "Live web search returned no usable snippets.",
        }
    )
    return {
        "relevant_docs": web_docs,
        "used_web_search": True,
        "trace_log": trace,
    }


# NODE 5: Grounded Answer Generator with Inline Citations
def generate_node(state: RAGState) -> dict:
    attempt = state.get("generation_attempts", 0) + 1
    question = state["question"]
    docs = state.get("relevant_docs") or []
    feedback = state.get("critique_feedback", "")
    trace = list(state.get("trace_log") or [])

    logger.info(f"[Generator | Pass {attempt}] Writing cited answer from {len(docs)} verified chunks...")

    evidence_blocks = []
    for idx, d in enumerate(docs, start=1):
        tag = f"Web {idx}" if d.get("id", "").startswith("web_") else f"Doc {idx}: {d['source']}, p.{d['page']}"
        evidence_blocks.append(f"[{tag}]\n{d['content']}")
    context_str = "\n\n---\n\n".join(evidence_blocks)

    revision_note = (
        f"\nIMPORTANT REVISION INSTRUCTION FROM CRITIC:\nYour previous draft failed verification because: {feedback}\nFix every issue strictly using ONLY the evidence below.\n"
        if feedback
        else ""
    )

    prompt = f"""
    You are a precision technical assistant in a Self-Corrective RAG system.
    Answer the user's question using ONLY the verified evidence blocks below.

    STRICT RULES:
    1. Never invent facts, numbers, or assumptions not explicitly present in the evidence.
    2. Cite every factual claim inline using the exact bracketed tag from the evidence, e.g. [Doc 1: File.pdf, p.2] or [Web 1].
    3. Use clear, well-structured Markdown (concise paragraphs or bullet points).
    {revision_note}

    User Question:
    {question}

    Verified Evidence:
    {context_str}
    """
    resp = get_llm(temperature=0.0).invoke(prompt)
    draft = (resp.text or "").strip()

    trace.append(
        {
            "step": f"Grounded Generation (Pass #{attempt})",
            "status": "info",
            "detail": f"Drafted {len(draft.split())}-word cited response from {len(docs)} verified sources.",
        }
    )
    return {
        "generation": draft,
        "generation_attempts": attempt,
        "trace_log": trace,
    }


# NODE 6: Dual Self-RAG Critics (Hallucination + Utility Check)
def self_critique_node(state: RAGState) -> dict:
    question = state["question"]
    draft = state.get("generation", "")
    docs = state.get("relevant_docs") or []
    attempt = state.get("generation_attempts", 1)
    trace = list(state.get("trace_log") or [])

    logger.info(f"[Self-RAG Dual Critic | Pass {attempt}] Auditing grounding & utility...")
    time.sleep(1.5)  # Brief breather to keep free-tier RPM smooth

    evidence_text = "\n\n".join([f"- ({d['source']}, p.{d['page']}): {d['content']}" for d in docs])

    # Critic 1: Groundedness / Hallucination Audit
    hallucination_llm = get_llm(temperature=0.0).with_structured_output(HallucinationGrade)
    h_grade = hallucination_llm.invoke(
        f"""
        Audit this draft answer against the source evidence.
        Are ALL factual claims in the draft strictly supported by the evidence below?

        Evidence:
        {evidence_text}

        Draft Answer:
        {draft}
        """
    )

    # Critic 2: Answer Utility Audit
    utility_llm = get_llm(temperature=0.0).with_structured_output(UtilityGrade)
    u_grade = utility_llm.invoke(
        f"""
        Evaluate whether this draft answer clearly and directly answers the user's question.

        User Question:
        {question}

        Draft Answer:
        {draft}
        """
    )

    is_grounded = h_grade.is_grounded
    is_useful = u_grade.is_useful

    if is_grounded and is_useful:
        trace.append(
            {
                "step": "Self-RAG Dual Critic",
                "status": "success",
                "detail": "Passed both checks: 100% Grounded (zero hallucinations) + High Answer Utility.",
            }
        )
        return {
            "is_grounded": True,
            "is_useful": True,
            "critique_feedback": "",
            "final_answer": draft,
            "abstained": False,
            "trace_log": trace,
        }

    reasons = []
    if not is_grounded:
        reasons.append(f"Hallucination detected: {h_grade.unsupported_claims}")
    if not is_useful:
        reasons.append(f"Incomplete answer: {u_grade.missing_aspects}")
    combined_feedback = " | ".join(reasons)

    trace.append(
        {
            "step": f"Self-RAG Dual Critic (Pass #{attempt})",
            "status": "healing",
            "detail": f"Rejected draft -> {combined_feedback}",
        }
    )
    logger.warning(f"[Self-RAG Critic] Draft rejected: {combined_feedback}")
    return {
        "is_grounded": is_grounded,
        "is_useful": is_useful,
        "critique_feedback": combined_feedback,
        "trace_log": trace,
    }


# NODE 7: Honest Abstention Guardrail
def abstain_node(state: RAGState) -> dict:
    question = state["question"]
    trace = list(state.get("trace_log") or [])
    logger.info("[Abstain Guardrail] Insufficient verified evidence — refusing to hallucinate.")

    msg = (
        f"### Insufficient Verified Evidence\n\n"
        f"I searched both your **local knowledge base** (including a HyDE query rewrite) and the **live web**, "
        f"but could not find reliable, verifiable facts to answer:\n\n"
        f"> *\"{question}\"*\n\n"
        f"To prevent hallucinations, this Self-Healing RAG pipeline abstained from guessing. "
        f"Try uploading a PDF covering this topic or rephrasing your question."
    )
    trace.append(
        {
            "step": "Abstention Guardrail",
            "status": "warning",
            "detail": "Abstained cleanly instead of guessing without verified evidence.",
        }
    )
    return {
        "final_answer": msg,
        "abstained": True,
        "trace_log": trace,
    }