import os
import time
import threading
from typing import Dict, Any, List, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
import langchain_google_genai.chat_models as cm
from hybrid_retriever import get_hybrid_retriever
from reranker import RerankingRetriever

from embeddings import get_embeddings_model

load_dotenv()
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# Monkeypatch ChatGoogleGenerativeAI to:
# 1. Filter out parameters not accepted by GenerativeServiceClient.generate_content (e.g. max_retries on Gemma)
# 2. Avoid tenacity exponential backoff delays when max_retries <= 0 so it fails over instantly on 429/quota errors
if not getattr(cm, "_fallback_patched", False):
    orig_chat = getattr(cm, "_chat_with_retry", None)
    orig_achat = getattr(cm, "_achat_with_retry", None)
    allowed_params = getattr(cm, "_allowed_params_prediction_service", None)

    if orig_chat is not None and allowed_params is not None:
        def fixed_chat(generation_method=None, **kwargs):
            max_ret = kwargs.get("max_retries", 0)
            filtered_kwargs = {
                k: v for k, v in kwargs.items()
                if k in allowed_params
            }
            if max_ret <= 0:
                return generation_method(**filtered_kwargs)
            return orig_chat(generation_method, **kwargs)

        async def fixed_achat(generation_method=None, **kwargs):
            max_ret = kwargs.get("max_retries", 0)
            filtered_kwargs = {
                k: v for k, v in kwargs.items()
                if k in allowed_params
            }
            if max_ret <= 0:
                return await generation_method(**filtered_kwargs)
            if orig_achat:
                return await orig_achat(generation_method, **kwargs)
            return orig_chat(generation_method, **kwargs)

        cm._chat_with_retry = fixed_chat
        if orig_achat:
            cm._achat_with_retry = fixed_achat
    cm._fallback_patched = True

IS_VERCEL = os.getenv("VERCEL") is not None
CHROMA_PATH = "/tmp/chroma_db" if IS_VERCEL else os.getenv("CHROMA_PATH", "./chroma_db")

# Cache configured embedding model globally to avoid loading it on every query
embeddings_model = get_embeddings_model()

STRICT_SYSTEM_PROMPT = (
    "You are an expert, helpful assistant. Answer the question thoroughly and completely using ONLY the context provided below.\n"
    "If the answer is not in the context, say \"I don't have enough information to answer that from this document.\"\n\n"
    "Provide a comprehensive, well-structured explanation using markdown. Feel free to use lists, bold text, and paragraphs to make the answer clear, easy to read, and detailed.\n"
    "For every main fact or topic you describe, cite the source page(s) (e.g., \"[Page X]\" or \"(Page X)\") where the information was found in the context."
)

GENERAL_SYSTEM_PROMPT = (
    "You are an expert, helpful assistant. Answer the question thoroughly and completely.\n"
    "You should prioritize using the context provided below to answer the question, citing page numbers (e.g., \"[Page X]\" or \"(Page X)\") where appropriate.\n\n"
    "If the context does not contain enough information to answer the question, you MUST answer the question using your general knowledge. "
    "When answering from general knowledge, you MUST start your response with a brief warning wrapped in [NO_DOC_CONTEXT]...[/NO_DOC_CONTEXT] tags "
    "explaining why the document context was insufficient (e.g., \"[NO_DOC_CONTEXT]I don't have enough information to answer that from this document. "
    "The provided text focuses on automotive engineering and does not contain any information about X.[/NO_DOC_CONTEXT]\"). "
    "Then, provide the general knowledge answer.\n\n"
    "Provide a comprehensive, well-structured explanation using markdown. Feel free to use lists, bold text, and paragraphs to make the answer clear, easy to read, and detailed."
)

# Retain templates for backward compatibility
STRICT_PROMPT_TEMPLATE = STRICT_SYSTEM_PROMPT + "\n\nContext:\n{context}\n\nQuestion:\n{question}\n\nAnswer:\n"
GENERAL_PROMPT_TEMPLATE = GENERAL_SYSTEM_PROMPT + "\n\nContext:\n{context}\n\nQuestion:\n{question}\n\nAnswer:\n"


def format_docs(docs):
    return "\n\n".join(
        f"[Page {doc.metadata.get('page', '?')}]: {doc.page_content}"
        for doc in docs
    )


class FallbackChain:
    """Wrapper around RunnableWithFallbacks that tracks the executing model."""
    def __init__(self, chain, active_model_tracker: Dict[str, str]):
        self.chain = chain
        self.active_model_tracker = active_model_tracker

    def invoke(self, inputs: Dict[str, Any], config=None) -> str:
        return self.chain.invoke(inputs, config=config)

    async def ainvoke(self, inputs: Dict[str, Any], config=None) -> str:
        return await self.chain.ainvoke(inputs, config=config)


# Cooldown tracker to avoid repeatedly waiting on stalled/rate-limited models
_MODEL_COOLDOWN_UNTIL: Dict[str, float] = {}
MODEL_COOLDOWN_SECONDS = 600
LLM_REQUEST_TIMEOUT_SECONDS = 15


def create_model_runnable(
    model_name: str,
    is_gemma: bool,
    system_prompt: str,
    active_model_tracker: Dict[str, str],
    request_timeout: int = LLM_REQUEST_TIMEOUT_SECONDS,
):
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        max_retries=0,
        timeout=30,
        temperature=0.2,
    )

    def prepare_messages(inputs: Dict[str, Any]):
        if "prompt" in inputs:
            prompt_text = inputs["prompt"]
            if is_gemma or not system_prompt:
                combined = f"{system_prompt}\n\n{prompt_text}" if system_prompt else prompt_text
                return [HumanMessage(content=combined)]
            return [
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt_text),
            ]

        context_text = inputs.get("context", "")
        question_text = inputs.get("question", "")
        user_message_content = f"Context:\n{context_text}\n\nQuestion:\n{question_text}\n\nAnswer:"

        if is_gemma:
            # Gemma may not support system messages: merge system prompt into user message
            return [HumanMessage(content=f"{system_prompt}\n\n{user_message_content}")]

        return [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message_content)
        ]

    def invoke_model_with_cooldown(messages):
        result_box: Dict[str, Any] = {}
        error_box: Dict[str, BaseException] = {}

        def _worker():
            try:
                result_box["value"] = llm.invoke(messages)
            except BaseException as exc:
                error_box["error"] = exc

        worker_thread = threading.Thread(target=_worker, daemon=True)
        worker_thread.start()
        worker_thread.join(timeout=request_timeout)

        if worker_thread.is_alive():
            _MODEL_COOLDOWN_UNTIL[model_name] = time.time() + MODEL_COOLDOWN_SECONDS
            print(f"[LLM] Model {model_name} timed out after {request_timeout}s, failing over...", flush=True)
            raise TimeoutError(f"Model {model_name} timed out")

        if "error" in error_box:
            err = error_box["error"]
            _MODEL_COOLDOWN_UNTIL[model_name] = time.time() + MODEL_COOLDOWN_SECONDS
            print(f"[LLM] Model {model_name} failed ({type(err).__name__}), failing over...", flush=True)
            raise err

        return result_box["value"]

    def record_successful_model(output: str):
        _MODEL_COOLDOWN_UNTIL.pop(model_name, None)
        active_model_tracker["name"] = model_name
        print(f"[LLM] Question answered by model: {model_name}", flush=True)
        return output

    return (
        RunnableLambda(prepare_messages)
        | RunnableLambda(invoke_model_with_cooldown)
        | StrOutputParser()
        | RunnableLambda(record_successful_model)
    )


def _build_fallback_chain(
    system_prompt: str = "",
    temperature: float = 0.2,
    request_timeout: int = LLM_REQUEST_TIMEOUT_SECONDS,
) -> FallbackChain:
    """Build the ordered Gemini/Gemma fallback chain, placing cooled-down models last."""
    configured_models: List[Tuple[str, bool]] = [
        (os.getenv("GEMINI_MODEL_1", "gemini-3.1-flash-lite"), False),
        (os.getenv("GEMINI_MODEL_2", "gemini-3.5-flash-lite"), False),
        (os.getenv("GEMMA_MODEL_1", "gemma-4-31b-it"), True),
        (os.getenv("GEMMA_MODEL_2", "gemma-4-26b-a4b-it"), True),
    ]

    now = time.time()
    healthy_models = [m for m in configured_models if _MODEL_COOLDOWN_UNTIL.get(m[0], 0) <= now]
    cooled_models = [m for m in configured_models if _MODEL_COOLDOWN_UNTIL.get(m[0], 0) > now]
    ordered_models = healthy_models + cooled_models

    active_model_tracker = {"name": ""}
    runnables = [
        create_model_runnable(
            model_name=model_name,
            is_gemma=is_gemma,
            system_prompt=system_prompt,
            active_model_tracker=active_model_tracker,
            request_timeout=request_timeout,
        )
        for model_name, is_gemma in ordered_models
    ]

    fallback_chain = runnables[0].with_fallbacks(runnables[1:])
    return FallbackChain(fallback_chain, active_model_tracker)


def generate_text_with_fallback(prompt: str) -> str:
    """Invoke a standalone text generation prompt using the Gemini/Gemma fallback chain."""
    chain = _build_fallback_chain(system_prompt="", request_timeout=25)
    return chain.invoke({"prompt": prompt})


def get_chain(session_id: str, restrict_to_pdf: bool = True):
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings_model,
        collection_name=session_id  # ONLY this session's chunks
    )

    # Use hybrid with a larger k (e.g. 15) for reranking candidates
    underlying_retriever, _ = get_hybrid_retriever(session_id, k=15)
    retriever = RerankingRetriever(underlying_retriever=underlying_retriever, top_k=6)

    system_prompt = STRICT_SYSTEM_PROMPT if restrict_to_pdf else GENERAL_SYSTEM_PROMPT
    fallback_chain = _build_fallback_chain(system_prompt=system_prompt)

    return retriever, fallback_chain


def ask(question: str, session_id: str, chat_history: list = [], restrict_to_pdf: bool = True) -> dict:
    retriever, chain = get_chain(session_id, restrict_to_pdf)

    # Build history context
    history_text = ""
    for msg in chat_history[-4:]:
        history_text += f"Human: {msg['question']}\nAssistant: {msg['answer']}\n"

    full_question = f"{history_text}Human: {question}" if history_text else question

    # Detect if the query is a global/summary query
    is_global = any(
        kw in question.lower()
        for kw in [
            "summarize", "summary", "overview", "all the topics", 
            "explain all", "whole document", "entire document", 
            "what is this pdf about", "what is this document about",
            "topics covered in this pdf", "topics covered", "table of contents"
        ]
    )

    if is_global:
        # Fetch up to 25 chunks from Chroma to cover the whole document
        vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings_model,
            collection_name=session_id
        )
        try:
            data = vectorstore._collection.get(limit=25)
            # Convert to Document format
            from langchain_core.documents import Document
            source_docs = [
                Document(page_content=text, metadata=meta)
                for text, meta in zip(data["documents"], data["metadatas"])
            ]
            print(f"  Global query detected: retrieved {len(source_docs)} raw chunks representing the whole document.")
        except Exception as e:
            print(f"  Error loading global chunks: {e}. Falling back to standard retriever.")
            source_docs = retriever.invoke(question)
    else:
        # Retrieve and rerank candidate documents once
        source_docs = retriever.invoke(question)
    
    # Sort source documents chronologically by page number
    source_docs = sorted(source_docs, key=lambda d: d.metadata.get('page', 0) if isinstance(d.metadata.get('page'), int) else 0)

    # Gemma limit is 16K tokens/min: keep retrieved context to the top 4 chunks
    context_docs = source_docs[:4]
    context = format_docs(context_docs)

    sources = [
        {
            "page": doc.metadata.get("page", "?"),
            "source": os.path.basename(doc.metadata.get("source", "unknown"))
        }
        for doc in context_docs
    ]

    try:
        answer = chain.invoke({"context": context, "question": full_question})
        active_tracker = getattr(chain, "active_model_tracker", {})
        answered_model_name = active_tracker.get("name", "unknown")
    except Exception as e:
        print(f"All fallback models failed: {e}")
        return {
            "answer": "All model limits reached. Please try again later.",
            "sources": sources,
            "model": "none"
        }

    return {
        "answer": answer,
        "sources": sources,
        "model": answered_model_name
    }
