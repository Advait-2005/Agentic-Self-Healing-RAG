# 🛡️ Hybrid Self-Corrective RAG (Self-CRAG) Studio
https://agentic-self-healing-rag-advait.streamlit.app

A production-grade, **100% cost-free** Retrieval-Augmented Generation system built with **LangGraph**, combining **Corrective-RAG (CRAG)** retrieval healing with **Self-RAG** dual-critic hallucination verification.

## ✨ Key Architectural Upgrades

- **Hybrid Retrieval (Dense Vector + BM25 + RRF):** Fuses semantic embeddings (`gemini-embedding-001` in ChromaDB) with exact lexical keyword search (`BM25Okapi`) via Reciprocal Rank Fusion ($k=30$) so exact error codes, standards, and formulas are never buried.
- **Pre-Generation CRAG Chunk Grader:** Evaluates retrieved chunks in a single batched Pydantic-structured call *before* generation, filtering out noisy or off-topic context.
- **Two-Stage Retrieval Self-Healing:**
  1. **HyDE + Keyword Query Rewrite:** Generates a sharper domain query and hypothetical document passage when first-pass local retrieval misses.
  2. **Live Web Search Fallback:** Automatically escalates to DuckDuckGo (`ddgs`) when local PDFs lack the answer.
- **Dual Self-RAG Critics:** Audits every draft response for **(1) Groundedness** (zero unsupported claims) and **(2) Answer Utility**, triggering an automated feedback-driven rewrite loop on failure.
- **Honest Abstention Guardrail:** Refuses to fabricate answers when neither local documents nor live web sources contain verifiable evidence.
- **Interactive Streamlit Studio:** Includes 1-click test scenarios, custom multi-PDF upload, live execution trace cards, and downloadable Markdown audit reports.

## 🧭 Architecture Flow

```mermaid
flowchart TD
    A["User Question"] --> B["Hybrid Retrieval (ChromaDB + BM25)"]
    B --> C["CRAG Chunk Grader"]
    C -- "Relevant Chunks Found" --> F["Grounded Answer Generator (Inline Citations)"]
    C -- "Miss (Attempt 1)" --> D["HyDE + Keyword Query Rewrite"]
    D --> B
    C -- "Miss (Attempt 2)" --> E["Live Web Fallback (DuckDuckGo)"]
    E -- "Web Evidence Found" --> F
    E -- "No Evidence" --> H["Honest Abstention Guardrail"]
    F --> G["Dual Self-RAG Critic (Hallucination + Utility)"]
    G -- "Verified Grounded & Useful" --> I["Final Cited Response + Live Trace"]
    G -- "Rejected (Attempt 1)" --> F
    G -- "Rejected (Attempt 2)" --> H
