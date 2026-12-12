import logging
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

# Timestamped logging so you can trace every step in the terminal
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SelfHealingRAG")


def set_api_key(api_key: str | None = None) -> bool:
    """
    Ensures GOOGLE_API_KEY is available in the environment from either:
    1) A user-supplied key in the Streamlit sidebar, or
    2) Local .env / Streamlit Community Cloud Secrets.
    """
    if api_key and api_key.strip():
        os.environ["GOOGLE_API_KEY"] = api_key.strip()
    return bool(os.environ.get("GOOGLE_API_KEY", "").strip())

def configure_langsmith() -> bool:
    """Enables LangSmith observability if LANGSMITH_API_KEY is configured."""
    api_key = os.environ.get("LANGSMITH_API_KEY", "").strip()
    if api_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ.setdefault("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
        os.environ.setdefault("LANGSMITH_PROJECT", "Agentic-Self-Healing-RAG")
        return True
    os.environ["LANGSMITH_TRACING"] = "false"
    return False

def get_llm(temperature: float = 0.0):
    """
    Returns a self-healing Gemini chat model chain.
    - temperature=0.0 keeps grading and answers factual and deterministic.
    - max_retries=3 + with_fallbacks() prevents free-tier burst crashes.
    """
    primary = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=temperature,
        timeout=60,
        max_retries=3,
    )
    backup = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=temperature,
        timeout=60,
        max_retries=3,
    )
    return primary.with_fallbacks([backup])


def get_embeddings():
    """
    Returns Google's free cloud-safe embedding model.
    Keeps server RAM low on Streamlit Community Cloud while delivering high recall.
    """
    return GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")