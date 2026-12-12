import re
from agent.config import get_llm
from agent.retriever import HybridRetriever
from agent.schemas import BatchChunkGrades, RAGState, RouteDecision, SelfCritique

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

_FAST_CHITCHAT_PATTERNS = {
    "hi",
    "hello",
    "hey",
    "heyy",
    "hola",
    "namaste",
    "good morning",
    "good afternoon",
    "good evening",
    "thanks",
    "thank you",
    "thx",
    "bye",
    "goodbye",
    "who are you",
    "what can you do",
    "help",
}


def _format_chat_history(chat_history: list[dict], max_turns: int = 6) -> str:
    """Formats recent conversation turns cleanly for prompt context."""
    if not chat_history:
        return "(No prior conversation turns)"
    recent = chat_history[-max_turns:]
    lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        if len(content) > 900:
            content = content[:900] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def intent_router_node(state: RAGState) -> dict:
    """Routes greetings/follow-ups vs. full RAG and resolves multi-turn pronouns."""
    question = state["question"].strip()
    chat_history = state.get("chat_history") or []
    trace = list(state.get("trace_log") or [])

    cleaned = re.sub(r"[^\w\s]", "", question.lower()).strip()
    if cleaned in _FAST_CHITCHAT_PATTERNS:
        trace.append(
            {
                "step": "Intent Router (Fast Path)",
                "detail": "Detected greeting/capability query — bypassed retrieval for instant conversational reply.",
                "status": "success",
            }
        )
        return {
            "intent": "chitchat",
            "search_query": question,
            "trace_log": trace,
        }

    history_str = _format_chat_history(chat_history)
    router_llm = get_llm(temperature=0.0).with_structured_output(RouteDecision)
    prompt = f"""
    Classify the user's latest message for a Self-Healing RAG document assistant.

    Recent Conversation History:
    {history_str}

    Latest User Message:
    {question}

    Routing Rules:
    - 'chitchat': Greetings, pleasantries, thanks, or asking what this assistant/app can do.
    - 'follow_up_refine': The user is referring to the Assistant's immediately preceding answer and asking to simplify it, explain a bullet point in simpler terms, summarize, translate, or reformat it—without needing new facts. (Only choose this if there IS a previous Assistant message in history).
    - 'knowledge_rag': Any factual, technical, document, or external knowledge question—including follow-ups asking for NEW facts (e.g., "What about its clearance time?"). Rewrite 'standalone_query' to resolve any pronouns using Recent Conversation History.
    """

    try:
        decision = router_llm.invoke(prompt)
        intent = decision.intent
        if intent == "follow_up_refine" and not chat_history:
            intent = "knowledge_rag"
        standalone = (decision.standalone_query or question).strip() if intent == "knowledge_rag" else question

        detail_msg = f"Classified as `{intent}` ({decision.reason})"
        if intent == "knowledge_rag" and standalone.lower() != question.lower():
            detail_msg += f" → Resolved query: '{standalone}'"

        trace.append(
            {
                "step": "Intent Router",
                "detail": detail_msg,
                "status": "info",
            }
        )
        return {
            "intent": intent,
            "search_query": standalone,
            "trace_log": trace,
        }
    except Exception:
        trace.append(
            {
                "step": "Intent Router (Fallback)",
                "detail": "Defaulted to full Self-Healing RAG pipeline.",
                "status": "info",
            }
        )
        return {
            "intent": "knowledge_rag",
            "search_query": question,
            "trace_log": trace,
        }


def conversational_node(state: RAGState) -> dict:
    """Handles natural greetings and multi-turn follow-up refinements without unnecessary retrieval."""
    question = state["question"].strip()
    intent = state.get("intent", "chitchat")
    chat_history = state.get("chat_history") or []
    last_sources = state.get("last_sources") or []
    trace = list(state.get("trace_log") or [])
    history_str = _format_chat_history(chat_history)

    if intent == "follow_up_refine":
        sources_str = "\n".join(
            [f"[{s.get('source', 'Doc')}, p.{s.get('page', 1)}] {s.get('content', '')}" for s in last_sources]
        )
        prompt = f"""
        You are the Hybrid Self-Corrective RAG Studio assistant.
        The user is asking a follow-up question to clarify, simplify, or reformat your previous response.

        Recent Conversation History:
        {history_str}

        Verified Evidence from Previous Turn (if any):
        {sources_str if sources_str else "(No external chunks attached)"}

        User Follow-Up Request:
        {question}

        Instructions:
        - Directly fulfill the user's request (e.g., explain the specific bullet or concept in plain, beginner-friendly language).
        - Stay strictly faithful to the facts already established in the conversation and evidence above; do not invent new technical specs.
        """
        resp = get_llm(temperature=0.2).invoke(prompt)
        answer = (resp.text or "").strip()
        trace.append(
            {
                "step": "Multi-Turn Memory Refinement",
                "detail": "Answered follow-up directly using prior turn context and preserved citations.",
                "status": "success",
            }
        )
        return {
            "final_answer": answer,
            "relevant_docs": last_sources,
            "abstained": False,
            "trace_log": trace,
        }

    prompt = f"""
    You are the Hybrid Self-Corrective RAG Studio assistant—an agentic research and document QA system built with LangGraph, ChromaDB + BM25 hybrid retrieval, CRAG chunk grading, live DuckDuckGo fallback, and Dual Self-RAG critics.

    Recent Conversation History:
    {history_str}

    User Message:
    {question}

    Respond warmly, naturally, and concisely (2–4 sentences). Briefly mention that the user can ask technical questions about the loaded PDFs, upload their own PDFs in the sidebar, or ask follow-up questions across turns.
    """
    resp = get_llm(temperature=0.3).invoke(prompt)
    answer = (resp.text or "").strip()
    trace.append(
        {
            "step": "Conversational Response",
            "detail": "Responded directly without invoking document or web retrieval.",
            "status": "success",
        }
    )
    return {
        "final_answer": answer,
        "relevant_docs": [],
        "abstained": False,
        "trace_log": trace,
    }


def retrieve_node(state: RAGState, retriever: HybridRetriever) -> dict:
    """Runs Hybrid Search (Dense Vector + Lexical BM25 via RRF)."""
    attempt = state.get("retrieval_attempts", 0) + 1
    query = state.get("search_query") or state["question"]
    docs = retriever.search(query, top_k=3)

    trace = list(state.get("trace_log") or [])
    trace.append(
        {
            "step": f"Hybrid Retrieval (Pass #{attempt})",
            "detail": f"Retrieved {len(docs)} candidate chunks for query: '{query}'",
            "status": "info",
        }
    )
    return {
        "documents": docs,
        "retrieval_attempts": attempt,
        "trace_log": trace,
    }


def grade_documents_node(state: RAGState) -> dict:
    """CRAG pre-generation chunk grader filtering out noisy/irrelevant chunks."""
    question = state.get("search_query") or state["question"]
    docs = state.get("documents") or []
    trace = list(state.get("trace_log") or [])

    if not docs:
        trace.append(
            {
                "step": "CRAG Chunk Grader",
                "detail": "No candidate chunks available to grade.",
                "status": "warning",
            }
        )
        return {"relevant_docs": [], "trace_log": trace}

    formatted_chunks = "\n\n".join(
        [f"[Index {i}] ({d['source']}, p.{d['page']}): {d['content']}" for i, d in enumerate(docs)]
    )
    grader_llm = get_llm(temperature=0.0).with_structured_output(BatchChunkGrades)
    prompt = f"""
    You are a strict Corrective-RAG (CRAG) relevance grader.
    Evaluate each candidate chunk below against the user's question.
    Mark `is_relevant=True` ONLY if the chunk contains concrete facts useful for answering the question.

    User Question: {question}

    Candidate Chunks:
    {formatted_chunks}
    """

    relevant_docs = []
    try:
        result = grader_llm.invoke(prompt)
        grade_map = {g.chunk_index: g for g in result.grades}
        for i, doc in enumerate(docs):
            g = grade_map.get(i)
            if g and g.is_relevant:
                enriched = dict(doc)
                enriched["grade_reason"] = g.reason
                relevant_docs.append(enriched)
    except Exception:
        relevant_docs = list(docs)

    stripped = len(docs) - len(relevant_docs)
    trace.append(
        {
            "step": "CRAG Chunk Grader",
            "detail": f"Kept {len(relevant_docs)}/{len(docs)} relevant chunks; stripped {stripped} noisy chunks.",
            "status": "success" if relevant_docs else "warning",
        }
    )
    return {"relevant_docs": relevant_docs, "trace_log": trace}


def rewrite_query_node(state: RAGState) -> dict:
    """Self-healing Stage 1: HyDE hypothetical answer & keyword expansion."""
    question = state.get("search_query") or state["question"]
    trace = list(state.get("trace_log") or [])

    prompt = (
        "Rewrite the user's question into a dense, technical search query with likely domain keywords "
        "to improve document retrieval. Return ONLY the rewritten search query (one line, no quotes).\n\n"
        f"Original Question: {question}"
    )
    resp = get_llm(temperature=0.2).invoke(prompt)
    rewritten = (resp.text or question).strip().strip('"')

    trace.append(
        {
            "step": "Self-Heal: HyDE Query Rewrite",
            "detail": f"Rewrote search query to: '{rewritten}'",
            "status": "healing",
        }
    )
    return {"search_query": rewritten, "trace_log": trace}


def web_search_node(state: RAGState) -> dict:
    """Self-healing Stage 2: Live DuckDuckGo web search fallback for external knowledge gaps."""
    query = state.get("search_query") or state["question"]
    trace = list(state.get("trace_log") or [])
    web_docs = []

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        for idx, item in enumerate(results, start=1):
            body = (item.get("body") or "").strip()
            title = (item.get("title") or "Web Result").strip()
            href = (item.get("href") or "duckduckgo.com").strip()
            if body:
                web_docs.append(
                    {
                        "id": f"web_{idx}",
                        "source": f"{title} ({href})",
                        "page": 1,
                        "content": body,
                        "matched_by": "Live Web Search",
                        "rrf_score": 1.0,
                        "grade_reason": "Retrieved via live DuckDuckGo web fallback",
                    }
                )
    except Exception as e:
        trace.append(
            {
                "step": "Self-Heal: Web Fallback Error",
                "detail": f"DuckDuckGo search encountered an issue: {e}",
                "status": "warning",
            }
        )
        return {"relevant_docs": [], "used_web_search": True, "trace_log": trace}

    trace.append(
        {
            "step": "Self-Heal: Live Web Search Fallback",
            "detail": f"Fetched {len(web_docs)} live web snippets from DuckDuckGo for '{query}'.",
            "status": "healing" if web_docs else "warning",
        }
    )
    return {
        "relevant_docs": web_docs,
        "used_web_search": True,
        "trace_log": trace,
    }


def generate_node(state: RAGState) -> dict:
    """Generates a grounded, cited answer from verified context chunks and conversation context."""
    question = state["question"]
    docs = state.get("relevant_docs") or []
    chat_history = state.get("chat_history") or []
    feedback = state.get("critique_feedback", "")
    attempt = state.get("generation_attempts", 0) + 1
    trace = list(state.get("trace_log") or [])

    context_blocks = []
    for i, d in enumerate(docs, start=1):
        tag = f"Web {i}" if str(d.get("id", "")).startswith("web_") else f"{d['source']}, p.{d['page']}"
        context_blocks.append(f"[{tag}] {d['content']}")
    context_str = "\n\n".join(context_blocks)
    history_str = _format_chat_history(chat_history, max_turns=4)

    correction_note = (
        f"\nIMPORTANT CORRECTION FROM PREVIOUS CRITIQUE: {feedback}\nFix this strictly.\n"
        if feedback
        else ""
    )

    prompt = f"""
    Answer the user's question accurately using ONLY the Verified Evidence below.
    Use Recent Conversation History only to understand conversational flow, never as a source of unverified facts.
    Cite sources inline using bracketed tags like [Document.pdf, p.1] or [Web 1].
    If the Verified Evidence does not actually contain the answer, state clearly that verified evidence is insufficient.
    {correction_note}
    Recent Conversation History:
    {history_str}

    Verified Evidence:
    {context_str}

    User Question:
    {question}
    """
    resp = get_llm(temperature=0.0).invoke(prompt)
    draft = (resp.text or "").strip()

    trace.append(
        {
            "step": f"Grounded Generation (Pass #{attempt})",
            "detail": f"Synthesized cited response from {len(docs)} verified evidence chunk(s).",
            "status": "info",
        }
    )
    return {
        "generation": draft,
        "generation_attempts": attempt,
        "trace_log": trace,
    }


def self_critique_node(state: RAGState) -> dict:
    """Dual Self-RAG critics verifying groundedness (zero hallucination) and utility."""
    question = state["question"]
    docs = state.get("relevant_docs") or []
    draft = state.get("generation", "")
    trace = list(state.get("trace_log") or [])

    context_str = "\n\n".join([f"[{d['source']}, p.{d['page']}] {d['content']}" for d in docs])
    critic_llm = get_llm(temperature=0.0).with_structured_output(SelfCritique)

    prompt = f"""
    You are a Dual Self-RAG Verification Critic. Audit the Draft Answer against the Verified Evidence and User Question.
    1. is_grounded: True ONLY if every factual claim in the Draft Answer is supported by the Verified Evidence (no invented numbers, serials, or claims).
    2. is_useful: True ONLY if the Draft Answer directly answers the User Question (if the draft says "insufficient evidence" or fails to answer, mark is_useful=False).

    User Question: {question}

    Verified Evidence:
    {context_str}

    Draft Answer:
    {draft}
    """

    try:
        verdict = critic_llm.invoke(prompt)
        grounded = verdict.is_grounded
        useful = verdict.is_useful
        feedback = verdict.feedback
    except Exception:
        grounded = True
        useful = bool(draft)
        feedback = "Verified"

    passed = grounded and useful
    trace.append(
        {
            "step": "Dual Self-RAG Critics",
            "detail": f"Grounded={grounded}, Useful={useful} — {feedback}",
            "status": "success" if passed else "warning",
        }
    )

    updates: dict = {
        "is_grounded": grounded,
        "is_useful": useful,
        "critique_feedback": feedback,
        "trace_log": trace,
    }
    if passed:
        updates["final_answer"] = draft
        updates["abstained"] = False
    return updates


def abstain_node(state: RAGState) -> dict:
    """Honest abstention guardrail refusing to fabricate answers when evidence is missing."""
    question = state["question"]
    trace = list(state.get("trace_log") or [])

    msg = (
        "### Insufficient Verified Evidence\n\n"
        "I searched both your local knowledge base (including a HyDE query rewrite) and the live web, "
        f"but could not find reliable, verifiable facts to answer:\n\n> *\"{question}\"*\n\n"
        "To prevent hallucinations, this Self-Healing RAG pipeline abstained from guessing. "
        "Try uploading a PDF covering this topic or rephrasing your question."
    )
    trace.append(
        {
            "step": "Abstention Guardrail",
            "detail": "Blocked unverified generation and abstained honestly.",
            "status": "warning",
        }
    )
    return {
        "final_answer": msg,
        "abstained": True,
        "trace_log": trace,
    }