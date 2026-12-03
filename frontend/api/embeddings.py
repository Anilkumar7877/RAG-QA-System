import os
import hashlib
from typing import Optional, List
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings

load_dotenv()
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", "backend", ".env"))

DEFAULT_PROVIDER = "huggingface"
HUGGINGFACE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = "models/gemini-embedding-001"

EMBEDDING_LIMIT_MESSAGE = "Embedding limit reached. Try again in a minute."
GEMINI_LIMIT_MESSAGE = "Embedding limit reached. Try again in a minute."


def get_embedding_limit_message(provider: Optional[str] = None) -> str:
    """Return user-facing error message based on provider."""
    selected_provider = (provider or get_embedding_provider()).strip().lower()
    if selected_provider == "gemini":
        return GEMINI_LIMIT_MESSAGE
    return EMBEDDING_LIMIT_MESSAGE


class EmbeddingLimitException(Exception):
    """Raised when an embedding provider returns a 429, 402, rate limit or credit exhaustion error."""
    def __init__(self, message: Optional[str] = None, provider: Optional[str] = None):
        msg = message or get_embedding_limit_message(provider)
        super().__init__(msg)


def is_embedding_limit_error(error: Exception) -> bool:
    """Check if an exception is a rate limit, credit exhaustion, or 429/402 error."""
    error_str = str(error).lower()
    error_type = type(error).__name__.lower()
    return (
        "429" in error_str
        or "402" in error_str
        or "credit" in error_str
        or "payment" in error_str
        or "quota" in error_str
        or "rate limit" in error_str
        or "rate_limit" in error_str
        or "resource_exhausted" in error_str
        or "resourceexhausted" in error_type
        or "exceeded" in error_str
    )


def get_embedding_provider() -> str:
    """Return configured embedding provider: 'huggingface' or 'gemini'."""
    provider = os.getenv("EMBEDDING_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    if provider in ("gemini", "google"):
        return "gemini"
    return "huggingface"


def get_embedding_batch_size(provider: Optional[str] = None) -> int:
    """Batch size for embedding requests: 32 for Hugging Face, 80 for Gemini."""
    selected_provider = (provider or get_embedding_provider()).strip().lower()
    if selected_provider == "gemini":
        return 80
    return 32


def get_embedding_model_name(provider: Optional[str] = None) -> str:
    """Return the model identifier for the active provider."""
    selected_provider = (provider or get_embedding_provider()).strip().lower()
    if selected_provider == "gemini":
        return GEMINI_MODEL
    return HUGGINGFACE_MODEL


class HuggingFaceInferenceClientEmbeddings(Embeddings):
    """Fallback embedding wrapper using huggingface_hub.InferenceClient directly."""
    def __init__(self, model: str = HUGGINGFACE_MODEL, token: Optional[str] = None):
        from huggingface_hub import InferenceClient
        self.model = model
        self.token = token
        self.client = InferenceClient(model=model, token=token)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        clean_texts = [text.replace("\n", " ") for text in texts]
        res = self.client.feature_extraction(clean_texts)
        if hasattr(res, "tolist"):
            return res.tolist()
        return [list(r) for r in res]

    def embed_query(self, text: str) -> List[float]:
        clean_text = text.replace("\n", " ")
        res = self.client.feature_extraction(clean_text)
        if hasattr(res, "tolist"):
            return res.tolist()
        return list(res)


def get_embeddings_model(provider: Optional[str] = None) -> Embeddings:
    """Instantiate and return the configured embedding model based on EMBEDDING_PROVIDER."""
    selected_provider = (provider or get_embedding_provider()).strip().lower()

    if selected_provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "DUMMY_KEY_FOR_INIT"
        return GoogleGenerativeAIEmbeddings(
            model=GEMINI_MODEL,
            google_api_key=api_key
        )

    # Hugging Face Inference API
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or None

    # If running locally outside Vercel and no HF token is set, fall back to local HuggingFaceEmbeddings
    if not hf_token and os.getenv("VERCEL") is None:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        except Exception:
            pass

    try:
        from langchain_huggingface import HuggingFaceEndpointEmbeddings
        return HuggingFaceEndpointEmbeddings(
            model=HUGGINGFACE_MODEL,
            huggingfacehub_api_token=hf_token
        )
    except Exception:
        try:
            from langchain_community.embeddings import HuggingFaceEndpointEmbeddings
            return HuggingFaceEndpointEmbeddings(
                model=HUGGINGFACE_MODEL,
                huggingfacehub_api_token=hf_token
            )
        except Exception:
            return HuggingFaceInferenceClientEmbeddings(
                model=HUGGINGFACE_MODEL,
                token=hf_token
            )
