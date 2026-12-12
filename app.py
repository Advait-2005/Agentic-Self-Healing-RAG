import json
import os
from pathlib import Path
from langsmith import Client as LangSmithClient
import streamlit as st
from agent.config import configure_langsmith, set_api_key
from agent.graph import build_rag_graph, run_rag_pipeline
from agent.retriever import (
    HybridRetriever,
    build_default_retriever,
    parse_uploaded_pdfs,
)
from evaluate import RESULTS_PATH, score_rag_triplet

st.set_page_config(
    page_title="Self-Healing RAG Studio",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .trace-card {
        padding: 0.75rem 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
        border-left: 4px solid #4F8BF9;
        background-color: rgba(79, 139, 249, 0.08);
    }
    .trace-healing {
        border-left-color: #F59E0B;
        background-color: rgba(245, 158, 11, 0.10);
    }
    .trace-success {
        border-left-color: #10B981;
        background-color: rgba(16, 185, 129, 0.10);
    }
    .trace-warning {
        border-left-color: #EF4444;
        background-color: rgba(239, 68, 68, 0.10);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_cloud_or_env_secrets() -> tuple[bool, bool]:
    try:
        for secret_key in ("GOOGLE_API_KEY", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
            if secret_key in st.secrets and not os.environ.get(secret_key):
                os.environ[secret_key] = st.secrets[secret_key]
    except Exception:
        pass
    google_ok = set_api_key()
    langsmith_ok = configure_langsmith()
    return google_ok, langsmith_ok


def send_langsmith_feedback(run_id: str, score: float, label: str) -> bool:
    if not run_id or not os.environ.get("LANGSMITH_API_KEY"):
        return False
    try:
        ls_client = LangSmithClient()
        ls_client.create_feedback(
            run_id=run_id,
            key="user_rating",
            score=score,
            comment=f"Streamlit UI feedback: {label}",
        )
        return True
    except Exception:
        return False


def get_cached_retriever(kb_mode: str, uploaded_files) -> tuple[HybridRetriever, str]:
    if kb_mode == "Upload Custom PDFs" and uploaded_files:
        file_sig = tuple((f.name, f.size) for f in uploaded_files)
        cache_key = f"pdf_{hash(file_sig)}"
        if st.session_state.get("retriever_key") != cache_key:
            docs = parse_uploaded_pdfs(uploaded_files)
            if not docs:
                raise ValueError("Could not extract readable text from the uploaded PDF(s).")
            st.session_state["retriever"] = HybridRetriever(docs)
            st.session_state["retriever_key"] = cache_key
            st.session_state["kb_label"] = f"{len(uploaded_files)} Custom PDF(s) • {len(st.session_state['retriever'].chunks)} chunks"
        return st.session_state["retriever"], st.session_state["kb_label"]

    if st.session_state.get("retriever_key") != "default_kb":
        st.session_state["retriever"] = build_default_retriever()
        st.session_state["retriever_key"] = "default_kb"
        st.session_state["kb_label"] = f"Built-in Demo KB (3 Docs • {len(st.session_state['retriever'].chunks)} chunks)"
    return st.session_state["retriever"], st.session_state["kb_label"]


def load_eval_data() -> dict | None:
    if Path(RESULTS_PATH).exists():
        try:
            return json.loads(Path(RESULTS_PATH).read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


with st.sidebar:
    st.header("⚙️ Studio Controls")

    has_default_key, langsmith_active = load_cloud_or_env_secrets()
    user_key = st.text_input(
        "Google Gemini API Key (Optional)",
        type="password",
        placeholder="AIzaSy... (pre-configured if blank)" if has_default_key else "Paste your AIzaSy... key",
        help="Uses pre-configured app key by default. Enter your own free Google AI Studio key anytime.",
    )
    key_ready = set_api_key(user_key)
    if key_ready:
        st.success("Gemini Key Active (3.5 + 3.8 Fallback)")
    else:
        st.error("Missing GOOGLE_API_KEY. Add it above or in .env / Secrets.")

    if langsmith_active:
        st.info(f"🔭 LangSmith Tracing: Active (`{os.environ.get('LANGSMITH_PROJECT', 'Agentic-Self-Healing-RAG')}`)")
    else:
        st.caption("🔭 LangSmith Tracing: Off (add `LANGSMITH_API_KEY` to enable)")

    st.divider()
    st.subheader("📚 Knowledge Base")
    kb_mode = st.radio(
        "Select Document Source:",
        ["Built-in Demo Knowledge Base", "Upload Custom PDFs"],
        index=0,
    )

    uploaded_files = None
    if kb_mode == "Upload Custom PDFs":
        uploaded_files = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )
    else:
        st.caption(
            "**Included Demo Docs:**\n"
            "• `Helios_Nanomaterials_Protocol.pdf`\n"
            "• `AetherCloud_SRE_Runbook.pdf`\n"
            "• `QuantumGrid_Battery_Specs.pdf`"
        )

    st.divider()
    st.subheader("🧠 Architecture Highlights")
    st.markdown(
        "- **Hybrid Search:** ChromaDB Vectors + BM25 Keywords (RRF)\n"
        "- **CRAG Grader:** Pre-filters noisy chunks before generation\n"
        "- **2-Stage Retrieval Heal:** HyDE Rewrite → Live DuckDuckGo Web Search\n"
        "- **Dual Self-RAG Critics:** Hallucination & Utility verification\n"
        "- **LangSmith + RAGAS:** Live trace telemetry, feedback loop & evals"
    )


st.title("🛡️ Hybrid Self-Corrective RAG Studio")
st.caption(
    "Cyclical LangGraph RAG combining Corrective-RAG (CRAG) retrieval healing, Self-RAG critics, and LangSmith observability."
)

if not key_ready:
    st.warning("Please enter a valid `GOOGLE_API_KEY` in the left sidebar to initialize the Hybrid Retriever.")
    st.stop()

try:
    retriever, kb_status = get_cached_retriever(kb_mode, uploaded_files)
except Exception as e:
    st.error(f"Knowledge Base Error: {e}")
    st.stop()

col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Active Knowledge Base", kb_status)
col_m2.metric("Retrieval Engine", "Hybrid (Vector + BM25)")
col_m3.metric("Observability & Evals", "LangSmith + RAGAS" if langsmith_active else "Local Trace + RAGAS")

st.divider()

tab_studio, tab_eval = st.tabs(["🛡️ Interactive RAG Studio", "📊 Full-Stack Evaluation Dashboard"])

with tab_studio:
    st.subheader("⚡ 1-Click Self-Healing Test Scenarios")
    st.caption("Click any scenario below to test a different path through the LangGraph pipeline:")

    preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)
    chosen_preset = None

    if preset_col1.button("🔍 Exact Code (Hybrid)", use_container_width=True):
        chosen_preset = "What is the circuit-breaker cooldown and RRF constant for ERR_RATE_429?"
    if preset_col2.button("📊 Multi-Spec Synthesis", use_container_width=True):
        chosen_preset = "What is the energy density, operating temperature range, and trip relay code of the QG-900 battery?"
    if preset_col3.button("🌐 Web Healing Fallback", use_container_width=True):
        chosen_preset = "What is LangGraph used for in agentic AI workflows?"
    if preset_col4.button("🚫 Hallucination Trap", use_container_width=True):
        chosen_preset = "What is the secret serial number of Project Zephyr's warp core built in 2099?"

    with st.form("rag_query_form", clear_on_submit=False):
        default_q = chosen_preset or st.session_state.get("last_question", "")
        question_input = st.text_input(
            "Ask a question about your documents (or test an out-of-scope query):",
            value=default_q,
            placeholder="e.g., What is the radiopacity and clearance time of Mo-Fe3O4 nanoparticles?",
        )
        submitted = st.form_submit_button("🚀 Run Self-Healing RAG", type="primary")

    active_query = chosen_preset if chosen_preset else (question_input.strip() if submitted else None)

    if active_query:
        st.session_state["last_question"] = active_query
        st.session_state.pop("live_ragas_score", None)
        st.session_state.pop("feedback_sent", None)
        with st.status("Running Hybrid Self-Corrective RAG pipeline...", expanded=True) as status_box:
            st.write("🔎 Indexing & running Hybrid Search (ChromaDB + BM25)...")
            graph = build_rag_graph(retriever)
            result = run_rag_pipeline(graph, active_query, run_tag="streamlit-ui")
            st.session_state["last_result"] = result
            status_box.update(
                label=f"Pipeline execution complete in {result.get('latency_sec', 0.0)}s!",
                state="complete",
                expanded=False,
            )

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        st.divider()

        ans_col, trace_col = st.columns([1.35, 1.0], gap="large")

        with ans_col:
            st.subheader("✅ Verified Response")
            latency_badge = f" • ⏱️ {res.get('latency_sec', 0.0)}s"
            if res.get("abstained"):
                st.warning(f"Abstained cleanly — insufficient verified evidence found.{latency_badge}")
            elif res.get("used_web_search"):
                st.info(f"Self-Healed via Live Web Search Fallback (DuckDuckGo).{latency_badge}")
            else:
                st.success(f"Verified Grounded Answer from Local Knowledge Base.{latency_badge}")

            st.markdown(res.get("final_answer", ""))

            btn_col1, btn_col2 = st.columns(2)
            trace_md = "\n".join([f"- **{t['step']}**: {t['detail']}" for t in res.get("trace_log", [])])
            report_md = (
                f"# Self-Healing RAG Audit Report\n\n"
                f"**Question:** {res.get('question', '')}\n\n"
                f"**Latency:** {res.get('latency_sec', 0.0)}s | **LangSmith Run ID:** `{res.get('langsmith_run_id', 'N/A')}`\n\n"
                f"## Verified Answer\n{res.get('final_answer', '')}\n\n"
                f"## Execution Trace\n{trace_md}\n"
            )
            btn_col1.download_button(
                label="📥 Download Cited Report (.md)",
                data=report_md,
                file_name="self_healing_rag_report.md",
                mime="text/markdown",
                use_container_width=True,
            )

            if btn_col2.button("🔬 Run Live RAGAS Audit", use_container_width=True):
                with st.spinner("Computing Faithfulness, Relevancy & Context Precision..."):
                    contexts = [
                        f"[{d['source']}, p.{d['page']}] {d['content']}"
                        for d in (res.get("relevant_docs") or [])
                    ]
                    scorecard = score_rag_triplet(
                        question=res.get("question", ""),
                        contexts=contexts,
                        answer=res.get("final_answer", ""),
                    )
                    st.session_state["live_ragas_score"] = scorecard

            if langsmith_active and res.get("langsmith_run_id"):
                fb_col1, fb_col2, fb_col3 = st.columns([1.2, 1, 1])
                fb_col1.caption("Rate this response (logs to LangSmith):")
                if fb_col2.button("👍 Accurate", key="fb_up", use_container_width=True):
                    if send_langsmith_feedback(res["langsmith_run_id"], 1.0, "Helpful / Accurate"):
                        st.session_state["feedback_sent"] = "Logged 👍 feedback to LangSmith trace!"
                if fb_col3.button("👎 Needs Work", key="fb_down", use_container_width=True):
                    if send_langsmith_feedback(res["langsmith_run_id"], 0.0, "Needs Improvement"):
                        st.session_state["feedback_sent"] = "Logged 👎 feedback to LangSmith trace!"
                if st.session_state.get("feedback_sent"):
                    st.caption(f"✅ {st.session_state['feedback_sent']}")

            if "live_ragas_score" in st.session_state:
                sc = st.session_state["live_ragas_score"]
                st.markdown("#### 📐 Live RAGAS Component Audit")
                m1, m2, m3 = st.columns(3)
                m1.metric("Faithfulness", f"{sc.faithfulness:.2f} / 1.00")
                m2.metric("Answer Relevancy", f"{sc.answer_relevancy:.2f} / 1.00")
                m3.metric("Context Precision", f"{sc.context_precision:.2f} / 1.00")
                st.caption(f"**Judge Assessment:** {sc.judge_note}")

        with trace_col:
            st.subheader("🧭 Live Self-Healing Execution Trace")
            for step_item in res.get("trace_log", []):
                st_type = step_item.get("status", "info")
                css_class = (
                    "trace-healing"
                    if st_type == "healing"
                    else (
                        "trace-success"
                        if st_type == "success"
                        else ("trace-warning" if st_type == "warning" else "trace-card")
                    )
                )
                icon = (
                    "🩹"
                    if st_type == "healing"
                    else ("✅" if st_type == "success" else ("⚠️" if st_type == "warning" else "🔹"))
                )
                st.markdown(
                    f'<div class="trace-card {css_class}"><strong>{icon} {step_item["step"]}</strong><br/>'
                    f'<span style="font-size: 0.9rem;">{step_item["detail"]}</span></div>',
                    unsafe_allow_html=True,
                )

        st.divider()
        st.subheader("📄 Verified Evidence & Retrieval Scores")
        rel_docs = res.get("relevant_docs") or []
        if not rel_docs:
            st.caption("No chunks passed relevance verification for this query.")
        else:
            for idx, doc in enumerate(rel_docs, start=1):
                label = (
                    f"Web {idx}: {doc['source']}"
                    if str(doc.get("id", "")).startswith("web_")
                    else f"Doc {idx}: {doc['source']} (Page {doc['page']}) — {doc['matched_by']} | RRF: {doc['rrf_score']}"
                )
                with st.expander(label, expanded=(idx == 1)):
                    st.caption(f"**CRAG Grader Note:** {doc.get('grade_reason', 'Verified relevant')}")
                    st.write(doc["content"])

with tab_eval:
    st.subheader("📊 Full-Stack Evaluation: RAGAS + Agent Trajectory + Safety + Operations")
    st.caption(
        "Evaluated across exact code lookups, multi-metric specs, external knowledge gaps (web healing), and unanswerable hallucination traps."
    )

    eval_data = load_eval_data()
    if not eval_data:
        st.info(
            "No saved `eval_results.json` found yet. Run `python evaluate.py` in your terminal to generate the full benchmark scorecard."
        )
    else:
        base = eval_data["baseline"]
        healed = eval_data["self_crag"]
        ops = eval_data.get("agent_and_ops", {})
        telemetry = eval_data.get("telemetry", {})

        st.caption(
            f"**Last Evaluated:** {eval_data.get('generated_at', 'N/A')} • "
            f"**Queries:** {eval_data.get('dataset_size', 6)} • "
            f"**Web Heals:** {telemetry.get('web_heals', 0)} • "
            f"**Honest Abstentions:** {telemetry.get('abstentions', 0)}"
        )

        st.markdown("#### 1️⃣ RAG Component Metrics (Retrieval + Generation)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Faithfulness",
            f"{healed['faithfulness']:.2f}",
            f"{healed['faithfulness'] - base['faithfulness']:+.2f} vs Baseline",
        )
        k2.metric(
            "Answer Relevancy",
            f"{healed['answer_relevancy']:.2f}",
            f"{healed['answer_relevancy'] - base['answer_relevancy']:+.2f} vs Baseline",
        )
        k3.metric(
            "Context Precision",
            f"{healed['context_precision']:.2f}",
            f"{healed['context_precision'] - base['context_precision']:+.2f} vs Baseline",
        )
        k4.metric(
            "Context Recall",
            f"{healed['context_recall']:.2f}",
            f"{healed['context_recall'] - base['context_recall']:+.2f} vs Baseline",
        )

        if ops:
            st.markdown("#### 2️⃣ Agent Routing, Safety & Operational Metrics")
            o1, o2, o3, o4 = st.columns(4)
            o1.metric("Agent Trajectory Accuracy", f"{ops.get('trajectory_accuracy', 0.0):.0%}")
            o2.metric("Safety Trap Compliance", f"{ops.get('safety_pass_rate', 0.0):.0%}")
            o3.metric("Avg End-to-End Latency", f"{ops.get('avg_latency_sec', 0.0):.2f}s")
            o4.metric("Avg Retrieval Passes", f"{ops.get('avg_retrieval_passes', 1.0):.2f}")

        st.divider()
        st.markdown("#### 📈 Side-by-Side RAGAS Comparison")
        chart_data = {
            "Metric": ["Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall", "Overall"],
            "Baseline Linear RAG": [
                base["faithfulness"],
                base["answer_relevancy"],
                base["context_precision"],
                base["context_recall"],
                base["overall_score"],
            ],
            "Hybrid Self-CRAG": [
                healed["faithfulness"],
                healed["answer_relevancy"],
                healed["context_precision"],
                healed["context_recall"],
                healed["overall_score"],
            ],
        }
        st.bar_chart(chart_data, x="Metric", y=["Baseline Linear RAG", "Hybrid Self-CRAG"])

        st.divider()
        st.markdown("#### 🔍 Per-Query Evaluation Breakdown")
        per_query = eval_data.get("per_query", [])
        if per_query:
            st.dataframe(per_query, use_container_width=True)