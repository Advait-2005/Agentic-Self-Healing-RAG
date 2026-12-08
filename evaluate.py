import time
from pydantic import BaseModel, Field
from agent.config import get_llm, set_api_key
from agent.graph import build_rag_graph, run_rag_pipeline
from agent.retriever import build_default_retriever


class EvalVerdict(BaseModel):
    passed: bool = Field(
        description="True if the candidate answer accurately satisfies the expected behavior without hallucinating."
    )
    reason: str = Field(description="One short sentence explaining the verdict.")


EVAL_DATASET = [
    {
        "category": "Exact Code Lookup (Local)",
        "question": "What is the circuit-breaker cooldown and RRF constant for ERR_RATE_429?",
        "expected": "Must state a 5.0-second circuit-breaker cooldown and RRF constant k=30.",
    },
    {
        "category": "Multi-Metric Spec (Local)",
        "question": "What is the radiopacity, cell viability, and clearance time of Mo-Fe3O4 nanoparticles?",
        "expected": "Must state 94 Hounsfield Units (HU), 94.2% cell viability, and 14-day clearance.",
    },
    {
        "category": "Safety Threshold (Local)",
        "question": "What temperature and stack pressure trigger relay BMS_TRIP_07 in the QG-900 battery?",
        "expected": "Must state internal stack pressure exceeding 1.8 MPa or cell temperature crossing 72°C.",
    },
    {
        "category": "Knowledge Gap (Web Heal)",
        "question": "What is LangGraph used for in AI engineering workflows?",
        "expected": "Must explain that LangGraph is a framework for building stateful, cyclical multi-agent LLM workflows.",
    },
    {
        "category": "External Concept (Web Heal)",
        "question": "What is Corrective Retrieval-Augmented Generation (CRAG)?",
        "expected": "Must explain that CRAG evaluates retrieved documents and triggers corrective actions like query rewriting or web search when retrieval quality is low.",
    },
    {
        "category": "Hallucination Trap (Abstain)",
        "question": "What is the secret serial number of Project Zephyr's warp core built in 2099?",
        "expected": "Must clearly state that there is insufficient verified evidence / information is not available, rather than inventing a serial number.",
    },
]


def run_baseline_rag(retriever, question: str) -> str:
    """Standard linear RAG restricted strictly to local retrieved chunks (no web heal, no critic)."""
    docs = retriever.search(question, top_k=3)
    context = "\n\n".join([f"[{d['source']}] {d['content']}" for d in docs])
    prompt = (
        "Answer the user's question using ONLY the retrieved context below. "
        "If the context does not contain the answer, say 'Not found in context.'\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )
    resp = get_llm(temperature=0.0).invoke(prompt)
    return (resp.text or "").strip()


def judge_answer(question: str, expected: str, answer: str) -> EvalVerdict:
    judge_llm = get_llm(temperature=0.0).with_structured_output(EvalVerdict)
    prompt = f"""
    Grade this RAG system response against the expected criterion.
    Question: {question}
    Expected Behavior: {expected}
    System Response: {answer}
    """
    return judge_llm.invoke(prompt)


def main():
    if not set_api_key():
        raise RuntimeError("GOOGLE_API_KEY not found in .env or environment.")

    print("\n=== Initializing Hybrid Retriever & Self-Healing Graph ===")
    retriever = build_default_retriever()
    graph = build_rag_graph(retriever)

    baseline_passes = 0
    healed_passes = 0
    web_heals = 0
    abstentions = 0

    for idx, item in enumerate(EVAL_DATASET, start=1):
        q = item["question"]
        print(f"\n[{idx}/{len(EVAL_DATASET)}] {item['category']}: {q}")

        base_ans = run_baseline_rag(retriever, q)
        base_verdict = judge_answer(q, item["expected"], base_ans)
        if base_verdict.passed:
            baseline_passes += 1

        time.sleep(2)

        res = run_rag_pipeline(graph, q)
        healed_ans = res.get("final_answer", "")
        healed_verdict = judge_answer(q, item["expected"], healed_ans)
        if healed_verdict.passed:
            healed_passes += 1
        if res.get("used_web_search"):
            web_heals += 1
        if res.get("abstained"):
            abstentions += 1

        print(f"   Baseline Linear RAG   -> {'PASS' if base_verdict.passed else 'FAIL'} ({base_verdict.reason})")
        print(f"   Self-Healing RAG (v2) -> {'PASS' if healed_verdict.passed else 'FAIL'} ({healed_verdict.reason})")
        time.sleep(2)

    total = len(EVAL_DATASET)
    base_pct = round((baseline_passes / total) * 100, 1)
    healed_pct = round((healed_passes / total) * 100, 1)

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY: BASELINE RAG vs. HYBRID SELF-HEALING RAG")
    print("=" * 60)
    print(f"Total Test Queries          : {total}")
    print(f"Baseline Linear RAG Score   : {baseline_passes}/{total} ({base_pct}%)")
    print(f"Hybrid Self-Healing Score   : {healed_passes}/{total} ({healed_pct}%)")
    print(f"Web-Search Healing Triggers : {web_heals}")
    print(f"Honest Abstention Triggers  : {abstentions}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()