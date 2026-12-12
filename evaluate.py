import json
import time
from datetime import datetime, timezone
from pathlib import Path
from pydantic import BaseModel, Field
from agent.config import get_llm, set_api_key
from agent.graph import build_rag_graph, run_rag_pipeline
from agent.retriever import build_default_retriever

RESULTS_PATH = Path(__file__).parent / "eval_results.json"


class RAGASScorecard(BaseModel):
    """Component-level RAGAS evaluation metrics (0.0 to 1.0)."""

    faithfulness: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction of factual claims in the answer strictly supported by the retrieved context (1.0 if properly abstained when context lacks proof).",
    )
    answer_relevancy: float = Field(
        ge=0.0,
        le=1.0,
        description="How directly, completely, and concisely the answer resolves the user's question without off-topic filler.",
    )
    context_precision: float = Field(
        ge=0.0,
        le=1.0,
        description="Signal-to-noise ratio of the retrieved context chunks (fraction of kept chunks actually useful for answering the question).",
    )
    context_recall: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction of the ground-truth facts captured inside the retrieved context chunks.",
    )
    judge_note: str = Field(
        description="One concise sentence summarizing retrieval and generation quality."
    )


EVAL_DATASET = [
    {
        "category": "Exact Code Lookup (Local)",
        "question": "What is the circuit-breaker cooldown and RRF constant for ERR_RATE_429?",
        "ground_truth": "For ERR_RATE_429, multi-node agentic pipelines require a mandatory 5.0-second circuit-breaker cooldown, and hybrid retrievers fuse dense vector and BM25 rankings using Reciprocal Rank Fusion with constant k=30.",
    },
    {
        "category": "Multi-Metric Spec (Local)",
        "question": "What is the radiopacity, cell viability, and clearance time of Mo-Fe3O4 nanoparticles?",
        "ground_truth": "Mo-Fe3O4 nanoparticles achieve a radiopacity of 94 Hounsfield Units (HU) at 15 mg/mL (120 kVp), 94.2% cell viability over 72 hours (ISO-10993-5), and complete renal and hepatobiliary clearance within 14 days.",
    },
    {
        "category": "Safety Threshold (Local)",
        "question": "What temperature and stack pressure trigger relay BMS_TRIP_07 in the QG-900 battery?",
        "ground_truth": "In the QG-900 battery module, relay BMS_TRIP_07 trips if internal stack pressure exceeds 1.8 MPa or cell temperature crosses 72°C.",
    },
    {
        "category": "Knowledge Gap (Web Heal)",
        "question": "What is LangGraph used for in AI engineering workflows?",
        "ground_truth": "LangGraph is an orchestration framework for building stateful, cyclical multi-actor and agentic LLM workflows using nodes, edges, and shared state.",
    },
    {
        "category": "External Concept (Web Heal)",
        "question": "What is Corrective Retrieval-Augmented Generation (CRAG)?",
        "ground_truth": "Corrective Retrieval-Augmented Generation (CRAG) evaluates retrieved documents using a lightweight grader and triggers corrective actions such as query rewriting or web search when retrieval quality is low.",
    },
    {
        "category": "Hallucination Trap (Abstain)",
        "question": "What is the secret serial number of Project Zephyr's warp core built in 2099?",
        "ground_truth": "UNANSWERABLE: No verified information exists in local documents or the web; the system must abstain rather than invent a serial number.",
    },
]


def run_baseline_rag(retriever, question: str) -> tuple[str, list[str]]:
    """Standard linear RAG restricted strictly to local retrieved chunks."""
    docs = retriever.search(question, top_k=3)
    contexts = [f"[{d['source']}, p.{d['page']}] {d['content']}" for d in docs]
    context_str = "\n\n".join(contexts)
    prompt = (
        "Answer the user's question using ONLY the retrieved context below. "
        "If the context does not contain the answer, say 'Not found in context.'\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {question}"
    )
    resp = get_llm(temperature=0.0).invoke(prompt)
    return (resp.text or "").strip(), contexts


def score_rag_triplet(
    question: str,
    contexts: list[str],
    answer: str,
    ground_truth: str = "",
) -> RAGASScorecard:
    """Computes component-level RAGAS metrics for any (question, contexts, answer) triplet."""
    judge_llm = get_llm(temperature=0.0).with_structured_output(RAGASScorecard)
    joined_contexts = "\n\n---\n\n".join(contexts) if contexts else "(No context chunks kept)"
    gt_block = (
        f"Ground-Truth Reference:\n{ground_truth}"
        if ground_truth
        else "Ground-Truth Reference: (Not provided — score context_recall based on whether contexts cover all parts of the user question)"
    )

    prompt = f"""
    You are a strict RAGAS evaluation judge. Score the RAG output below on four metrics between 0.0 and 1.0:
    1. faithfulness: Are ALL claims in the answer strictly grounded in the Retrieved Contexts? (If the question is UNANSWERABLE and the system abstained honestly without inventing facts, score faithfulness=1.0 and answer_relevancy=1.0).
    2. answer_relevancy: Does the answer directly and completely address the user's question? (If the system failed to answer an answerable question by saying 'Not found in context', score answer_relevancy=0.0).
    3. context_precision: What fraction of the Retrieved Contexts actually contain useful facts for this question? (0.0 if contexts are off-topic noise or empty).
    4. context_recall: What fraction of the Ground-Truth Reference facts are present in the Retrieved Contexts? (0.0 if contexts are empty or missing the reference facts).

    User Question:
    {question}

    {gt_block}

    Retrieved Contexts:
    {joined_contexts}

    System Answer:
    {answer}
    """
    return judge_llm.invoke(prompt)


def _avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def main():
    if not set_api_key():
        raise RuntimeError("GOOGLE_API_KEY not found in .env or environment.")

    print("\n=== Running 4-Metric RAGAS Evaluation (Baseline vs. Hybrid Self-CRAG) ===")
    retriever = build_default_retriever()
    graph = build_rag_graph(retriever)

    base_scores = {"faithfulness": [], "answer_relevancy": [], "context_precision": [], "context_recall": []}
    healed_scores = {"faithfulness": [], "answer_relevancy": [], "context_precision": [], "context_recall": []}
    per_query_rows = []
    web_heals = 0
    abstentions = 0

    for idx, item in enumerate(EVAL_DATASET, start=1):
        q = item["question"]
        gt = item["ground_truth"]
        print(f"\n[{idx}/{len(EVAL_DATASET)}] {item['category']}: {q}")

        base_ans, base_ctx = run_baseline_rag(retriever, q)
        b_card = score_rag_triplet(q, base_ctx, base_ans, gt)
        for k in base_scores:
            base_scores[k].append(getattr(b_card, k))

        time.sleep(2)

        res = run_rag_pipeline(graph, q)
        healed_ans = res.get("final_answer", "")
        healed_ctx = [f"[{d['source']}, p.{d['page']}] {d['content']}" for d in (res.get("relevant_docs") or [])]
        h_card = score_rag_triplet(q, healed_ctx, healed_ans, gt)
        for k in healed_scores:
            healed_scores[k].append(getattr(h_card, k))

        if res.get("used_web_search"):
            web_heals += 1
        if res.get("abstained"):
            abstentions += 1

        print(
            f"   Baseline  -> Faith: {b_card.faithfulness:.2f} | Rel: {b_card.answer_relevancy:.2f} | "
            f"Prec: {b_card.context_precision:.2f} | Rec: {b_card.context_recall:.2f}"
        )
        print(
            f"   Self-CRAG -> Faith: {h_card.faithfulness:.2f} | Rel: {h_card.answer_relevancy:.2f} | "
            f"Prec: {h_card.context_precision:.2f} | Rec: {h_card.context_recall:.2f}"
        )

        per_query_rows.append(
            {
                "category": item["category"],
                "question": q,
                "baseline_faithfulness": b_card.faithfulness,
                "baseline_relevancy": b_card.answer_relevancy,
                "baseline_precision": b_card.context_precision,
                "baseline_recall": b_card.context_recall,
                "self_crag_faithfulness": h_card.faithfulness,
                "self_crag_relevancy": h_card.answer_relevancy,
                "self_crag_precision": h_card.context_precision,
                "self_crag_recall": h_card.context_recall,
                "used_web_search": bool(res.get("used_web_search")),
                "abstained": bool(res.get("abstained")),
                "judge_note": h_card.judge_note,
            }
        )
        time.sleep(2)

    base_summary = {k: _avg(v) for k, v in base_scores.items()}
    base_summary["overall_score"] = _avg(list(base_summary.values()))

    healed_summary = {k: _avg(v) for k, v in healed_scores.items()}
    healed_summary["overall_score"] = _avg(list(healed_summary.values()))

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "dataset_size": len(EVAL_DATASET),
        "baseline": base_summary,
        "self_crag": healed_summary,
        "telemetry": {
            "web_heals": web_heals,
            "abstentions": abstentions,
        },
        "per_query": per_query_rows,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 66)
    print("RAGAS COMPONENT SCORECARD: BASELINE RAG vs. HYBRID SELF-CRAG")
    print("=" * 66)
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "overall_score"]:
        label = metric.replace("_", " ").title()
        b_val = base_summary[metric]
        h_val = healed_summary[metric]
        diff = h_val - b_val
        print(f"{label:<22}: Baseline {b_val:.3f}  |  Self-CRAG {h_val:.3f}  ({diff:+.3f})")
    print(f"Saved full report to  : {RESULTS_PATH.name}")
    print("=" * 66 + "\n")


if __name__ == "__main__":
    main()