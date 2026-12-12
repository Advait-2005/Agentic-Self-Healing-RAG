import json
import os
from pathlib import Path
import streamlit as st
from agent.config import set_api_key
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


def load_cloud_or_env_key() -> bool:
    """Loads GOOGLE_API_KEY from Streamlit Secrets (if deployed) or local .env."""
    try:
        if "GOOGLE_API_KEY" in st.secrets and not os.environ.get("GOOGLE_API_KEY"):
            os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass
    return set_api_key()


def get_cached_retriever(kb_mode: str, uploaded_files) -> tuple[HybridRetriever, str]:
    """Builds and caches the HybridRetriever in session_state to avoid re-embedding."""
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
    """Loads saved RAGAS benchmark results from eval_results.json if available."""
    if Path(RESULTS_PATH).exists():
        try:
            return json.loads(Path(RESULTS_PATH).read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


with st.sidebar:
    st.header("⚙️ Studio Controls")

    has_default_key = load_cloud_or_env_key()
    user_key = st.text_input(
        "Google Gemini API Key (Optional)",
        type="password",
        placeholder="AIzaSy... (pre-configured if blank)" if has_default_key else "Paste your AIzaSy... key",
        help="Uses pre-configured app key by default. Enter your own free Google AI Studio key anytime.",
    )
    key_ready = set_api_key(user_key)
    if key_ready:
        st.success("API Key Active (Gemini 3.5 + 3.8 Fallback)")
    else:
        st.error("Missing GOOGLE_API_KEY. Add it above or in .env / Secrets.")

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
        "- **RAGAS Evaluation:** Component-level faithfulness & recall scoring"
    )


st.title("🛡️ Hybrid Self-Corrective RAG Studio")
st.caption(
    "Cyclical LangGraph RAG combining Corrective-RAG (CRAG) retrieval healing with Self-RAG hallucination & utility critics."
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
col_m3.metric("Verification Gate", "CRAG + Dual Self-RAG")

st.divider()

tab_studio, tab_eval = st.tabs(["🛡️ Interactive RAG Studio", "📊 RAGAS Evaluation & Benchmarks"])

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
        with st.status("Running Hybrid Self-Corrective RAG pipeline...", expanded=True) as status_box:
            st.write("🔎 Indexing & running Hybrid Search (ChromaDB + BM25)...")
            graph = build_rag_graph(retriever)
            result = run_rag_pipeline(graph, active_query)
            st.session_state["last_result"] = result
            status_box.update(label="Pipeline execution complete!", state="complete", expanded=False)

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        st.divider()

        ans_col, trace_col = st.columns([1.35, 1.0], gap="large")

        with ans_col:
            st.subheader("✅ Verified Response")
            if res.get("abstained"):
                st.warning("Abstained cleanly — insufficient verified evidence found.")
            elif res.get("used_web_search"):
                st.info("Self-Healed via Live Web Search Fallback (DuckDuckGo).")
            else:
                st.success("Verified Grounded Answer from Local Knowledge Base.")

            st.markdown(res.get("final_answer", ""))

            btn_col1, btn_col2 = st.columns(2)
            trace_md = "\n".join([f"- **{t['step']}**: {t['detail']}" for t in res.get("trace_log", [])])
            report_md = (
                f"# Self-Healing RAG Audit Report\n\n"
                f"**Question:** {res.get('question', '')}\n\n"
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
    st.subheader("📊 Component-Level RAGAS Benchmark: Baseline RAG vs. Hybrid Self-CRAG")
    st.caption(
        "Evaluated across exact code lookups, multi-metric specs, external knowledge gaps (web healing), and unanswerable hallucination traps."
    )

    eval_data = load_eval_data()
    if not eval_data:
        st.info(
            "No saved `eval_results.json` found yet. Run `python evaluate.py` in your terminal to generate the full 6-query benchmark scorecard."
        )
    else:
        base = eval_data["baseline"]
        healed = eval_data["self_crag"]
        telemetry = eval_data.get("telemetry", {})

        st.caption(
            f"**Last Evaluated:** {eval_data.get('generated_at', 'N/A')} • "
            f"**Queries:** {eval_data.get('dataset_size', 6)} • "
            f"**Web Heals Triggered:** {telemetry.get('web_heals', 0)} • "
            f"**Honest Abstentions:** {telemetry.get('abstentions', 0)}"
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Faithfulness (Groundedness)",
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

        st.divider()
        st.markdown("#### 📈 Side-by-Side Metric Comparison")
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