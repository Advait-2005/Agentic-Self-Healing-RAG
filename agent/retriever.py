import re
import uuid
import chromadb
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from agent.config import get_embeddings, logger


# Built-in multi-domain knowledge base so website visitors can test immediately
SAMPLE_DOCUMENTS = [
    Document(
        page_content=(
            "Project Helios Technical Protocol (Doc ID: HEL-204): Molybdenum-doped iron oxide "
            "nanoparticles (Mo-Fe3O4) are synthesized via a solvothermal autoclave route at 180°C "
            "for 12 hours using ethylene glycol as both solvent and reducing agent. X-ray attenuation "
            "testing at 120 kVp confirms a radiopacity of 94 Hounsfield Units (HU) at 15 mg/mL, "
            "exceeding the clinical visibility threshold of 85 HU. Biocompatibility assays following "
            "ISO-10993-5 standards demonstrate 94.2% cell viability over 72 hours, with complete renal "
            "and hepatobiliary clearance observed within 14 days."
        ),
        metadata={"source": "Helios_Nanomaterials_Protocol.pdf", "page": 1},
    ),
    Document(
        page_content=(
            "AetherCloud Incident Runbook (Code: ERR_RATE_429): When upstream LLM inference gateways "
            "return HTTP 429 RESOURCE_EXHAUSTED or HTTP 503 UNAVAILABLE, workers must trigger an "
            "exponential backoff starting at 2.0 seconds with jitter, capped at 3 retries. For multi-node "
            "agentic pipelines, insert a mandatory 5.0-second circuit-breaker cooldown before invoking "
            "high-token critic or aggregation prompts. Hybrid retrievers should fuse dense vector "
            "rankings with BM25 lexical rankings using Reciprocal Rank Fusion (RRF constant k=30) so "
            "exact error identifiers like ERR_RATE_429 are never buried by generic semantic matches."
        ),
        metadata={"source": "AetherCloud_SRE_Runbook.pdf", "page": 4},
    ),
    Document(
        page_content=(
            "QuantumGrid Solid-State Cell Specification (Rev 3.2): The QG-900 lithium-argyrodite "
            "solid-state battery module delivers an energy density of 415 Wh/kg at a nominal cell "
            "voltage of 3.85 V. Continuous discharge is rated at 3C between -20°C and 65°C without "
            "active liquid cooling. If internal stack pressure exceeds 1.8 MPa or cell temperature "
            "crosses 72°C, the Battery Management System (BMS) immediately trips relay BMS_TRIP_07 "
            "to isolate the pack."
        ),
        metadata={"source": "QuantumGrid_Battery_Specs.pdf", "page": 2},
    ),
]


def _tokenize(text: str) -> list[str]:
    """Tokenizer that preserves exact technical codes like ERR_RATE_429 or ISO-10993."""
    return re.findall(r"[a-z0-9_-]+", text.lower())


def parse_uploaded_pdfs(uploaded_files) -> list[Document]:
    """Extracts page-level Documents with source and page metadata from Streamlit PDF uploads."""
    docs: list[Document] = []
    for file_obj in uploaded_files:
        reader = PdfReader(file_obj)
        file_name = getattr(file_obj, "name", "uploaded_document.pdf")
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": file_name, "page": page_idx},
                    )
                )
    return docs


def split_documents(
    documents: list[Document], chunk_size: int = 750, chunk_overlap: int = 120
) -> list[Document]:
    """Splits documents into clean overlapping chunks while preserving source/page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


class HybridRetriever:
    """
    Combines ChromaDB dense vector search with BM25 keyword search using
    Reciprocal Rank Fusion (RRF) for high recall on both concepts and exact identifiers.
    """

    def __init__(self, documents: list[Document]):
        self.chunks = split_documents(documents)
        if not self.chunks:
            raise ValueError("No readable text chunks found to index.")

        self.chunk_ids = [f"chunk_{i}" for i in range(len(self.chunks))]

        # 1. Build sparse BM25 keyword index
        tokenized_corpus = [_tokenize(doc.page_content) for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Build in-memory ChromaDB dense vector index
        self.embeddings = get_embeddings()
        self.client = chromadb.Client()
        collection_name = f"rag_{uuid.uuid4().hex[:8]}"
        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        texts = [doc.page_content for doc in self.chunks]
        vectors = self.embeddings.embed_documents(texts)
        metadatas = [
            {
                "source": str(doc.metadata.get("source", "Document")),
                "page": int(doc.metadata.get("page", 1)),
            }
            for doc in self.chunks
        ]

        self.collection.add(
            ids=self.chunk_ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas,
        )
        logger.info(f"[Retriever] Indexed {len(self.chunks)} chunks into Hybrid Store (Vector + BM25).")

    def search(self, query: str, top_k: int = 4, rrf_k: int = 30) -> list[dict]:
        """
        Runs dense vector search + BM25 search and merges rankings via Reciprocal Rank Fusion.
        """
        if not self.chunks:
            return []

        n_candidates = min(len(self.chunks), max(top_k * 2, 6))

        # A. Dense Vector Search
        query_vec = self.embeddings.embed_query(query)
        vec_res = self.collection.query(query_embeddings=[query_vec], n_results=n_candidates)
        vec_ids = vec_res["ids"][0] if vec_res and vec_res.get("ids") else []

        # B. Sparse BM25 Keyword Search
        query_tokens = _tokenize(query)
        bm25_scores = self.bm25.get_scores(query_tokens)
        ranked_bm25_indices = sorted(
            range(len(self.chunks)), key=lambda i: bm25_scores[i], reverse=True
        )
        bm25_ids = [
            self.chunk_ids[i]
            for i in ranked_bm25_indices[:n_candidates]
            if bm25_scores[i] > 0
        ]

        # C. Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[str, float] = {}
        for rank, cid in enumerate(vec_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        for rank, cid in enumerate(bm25_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

        results = []
        id_to_idx = {cid: idx for idx, cid in enumerate(self.chunk_ids)}
        for cid in sorted_ids:
            idx = id_to_idx[cid]
            doc = self.chunks[idx]
            in_vec = cid in vec_ids
            in_bm25 = cid in bm25_ids
            match_type = (
                "Hybrid (Vector + BM25)"
                if (in_vec and in_bm25)
                else ("Semantic Vector" if in_vec else "BM25 Keyword")
            )
            results.append(
                {
                    "id": cid,
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", "Document"),
                    "page": doc.metadata.get("page", 1),
                    "rrf_score": round(rrf_scores[cid], 4),
                    "matched_by": match_type,
                }
            )
        return results


def build_default_retriever() -> HybridRetriever:
    """Creates a ready-to-use HybridRetriever loaded with the built-in sample documents."""
    return HybridRetriever(SAMPLE_DOCUMENTS)