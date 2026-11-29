import os
import time
import json
import sqlite3
import hashlib
from typing import Callable, Optional, List, Dict
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from embeddings import (
    get_embeddings_model,
    get_embedding_provider,
    get_embedding_batch_size,
    get_embedding_model_name,
    is_embedding_limit_error,
    get_embedding_limit_message,
    EmbeddingLimitException,
    EMBEDDING_LIMIT_MESSAGE,
    GEMINI_LIMIT_MESSAGE,
)

load_dotenv()
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", "backend", ".env"))

IS_VERCEL = os.getenv("VERCEL") is not None
CHROMA_PATH = "/tmp/chroma_db" if IS_VERCEL else os.getenv("CHROMA_PATH", "./chroma_db")

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
MAX_CHUNK_COUNT = 300
RATE_LIMIT_WINDOW_SECONDS = 60.0

# Backward compatibility aliases
GeminiRateLimitException = EmbeddingLimitException
is_rate_limit_error = is_embedding_limit_error
GEMINI_LIMIT_MESSAGE = EMBEDDING_LIMIT_MESSAGE

# Global embedding helper
def get_active_embeddings(provider: Optional[str] = None):
    return get_embeddings_model(provider)

embeddings_model = get_embeddings_model()


def compute_chunk_hash(text: str) -> str:
    """Calculate SHA-256 hash for a chunk's text content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_cache_db_path() -> str:
    """Return path to SQLite database storing cached chunk embeddings."""
    os.makedirs(CHROMA_PATH, exist_ok=True)
    return os.path.join(CHROMA_PATH, "embeddings_cache.sqlite3")


def init_embedding_cache():
    """Ensure SQLite table for chunk embeddings cache exists with model column."""
    cache_path = get_cache_db_path()
    with sqlite3.connect(cache_path) as conn:
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(chunk_embeddings)")
        cols = [col[1] for col in cur.fetchall()]
        if not cols:
            conn.execute("""
                CREATE TABLE chunk_embeddings (
                    chunk_hash TEXT,
                    model TEXT DEFAULT 'sentence-transformers/all-MiniLM-L6-v2',
                    embedding TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (chunk_hash, model)
                )
            """)
        elif "model" not in cols:
            conn.execute("ALTER TABLE chunk_embeddings ADD COLUMN model TEXT DEFAULT 'sentence-transformers/all-MiniLM-L6-v2'")


def get_cached_chunk_embeddings(chunk_hashes: List[str], model_name: Optional[str] = None) -> Dict[str, List[float]]:
    """Retrieve already embedded vectors matching the requested model and dimensions."""
    cache_path = get_cache_db_path()
    if not os.path.exists(cache_path):
        return {}

    active_model = model_name or get_embedding_model_name()
    expected_dim = 384 if "minilm" in active_model.lower() else 768

    cached_map: Dict[str, List[float]] = {}
    try:
        with sqlite3.connect(cache_path) as conn:
            cursor = conn.cursor()
            for i in range(0, len(chunk_hashes), 500):
                batch = chunk_hashes[i:i + 500]
                placeholders = ",".join("?" for _ in batch)
                cursor.execute(
                    f"SELECT chunk_hash, embedding FROM chunk_embeddings WHERE chunk_hash IN ({placeholders}) AND (model = ? OR model IS NULL)",
                    batch + [active_model]
                )
                for chunk_hash, embedding_json in cursor.fetchall():
                    try:
                        emb = json.loads(embedding_json)
                        if isinstance(emb, list) and len(emb) == expected_dim:
                            cached_map[chunk_hash] = emb
                    except Exception:
                        pass
    except Exception as e:
        print(f"Warning: error reading chunk embeddings cache: {e}")
    return cached_map


def save_chunk_embeddings_to_cache(hash_to_embedding: Dict[str, List[float]], model_name: Optional[str] = None):
    """Persist newly computed chunk embeddings into the SQLite cache."""
    if not hash_to_embedding:
        return
    cache_path = get_cache_db_path()
    active_model = model_name or get_embedding_model_name()
    try:
        with sqlite3.connect(cache_path) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO chunk_embeddings (chunk_hash, model, embedding) VALUES (?, ?, ?)",
                [(chash, active_model, json.dumps(emb)) for chash, emb in hash_to_embedding.items()]
            )
    except Exception as e:
        print(f"Warning: error saving chunk embeddings to cache: {e}")


def ingest_pdf(
    pdf_path: str,
    session_id: str,
    progress_callback: Optional[Callable[[str], None]] = None
) -> int:
    """Ingest a PDF document into a Chroma vector store collection.

    - Splits into chunks with chunk_size 1200, overlap 150.
    - Rejects document if chunks > 300 before any embedding.
    - Hashes chunks (sha256) and skips chunks already embedded.
    - Sends uncached chunks in batches (about 32 for Hugging Face, 80 for Gemini).
    - On 429 or credit errors, stops immediately without retry and raises EmbeddingLimitException.
    - Reports progress for multi-batch ingestion ("Embedding 32/64...").
    - Preserves Chroma collection schemas and retriever logic.
    """
    print(f"Loading {pdf_path}...")
    loader = PyMuPDFLoader(pdf_path)
    docs = loader.load()
    print(f"  Loaded {len(docs)} pages")

    # 1. Chunk size about 1000-1500 characters, overlap 150
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    print(f"  Split into {len(chunks)} chunks")

    if len(chunks) == 0:
        raise ValueError(
            f"No text extracted from {pdf_path}. "
            "PDF may be scanned or image-based."
        )

    # 4. Reject PDF if it exceeds 300 chunks before embedding
    if len(chunks) > MAX_CHUNK_COUNT:
        raise ValueError(
            f"Document is too large: {len(chunks)} chunks exceeds the {MAX_CHUNK_COUNT} chunks limit. "
            "Please upload a smaller document."
        )

    # Ensure embedding cache table exists
    init_embedding_cache()

    provider = get_embedding_provider()
    active_model = get_embedding_model_name(provider)
    batch_size = get_embedding_batch_size(provider)
    active_embeddings = get_active_embeddings(provider)

    # 3. Hash each chunk (sha256)
    chunk_hashes = [compute_chunk_hash(chunk.page_content) for chunk in chunks]

    # Query cache for already embedded chunks
    cached_embeddings = get_cached_chunk_embeddings(chunk_hashes, active_model)

    # Identify uncached unique chunks to embed
    unique_uncached_texts: Dict[str, str] = {}
    for i, chash in enumerate(chunk_hashes):
        if chash not in cached_embeddings and chash not in unique_uncached_texts:
            unique_uncached_texts[chash] = chunks[i].page_content

    unique_uncached_hashes = list(unique_uncached_texts.keys())
    uncached_texts_list = [unique_uncached_texts[h] for h in unique_uncached_hashes]
    total_to_embed = len(uncached_texts_list)

    print(
        f"  Provider: {provider} ({active_model}) | "
        f"Total chunks: {len(chunks)} | "
        f"Already cached: {len(cached_embeddings)} | "
        f"Need embedding: {total_to_embed}"
    )

    # 2. Embed uncached chunks in batches (about 32 for Hugging Face, 80 for Gemini)
    if total_to_embed > 0:
        batches = [
            uncached_texts_list[i:i + batch_size]
            for i in range(0, total_to_embed, batch_size)
        ]
        batch_hashes = [
            unique_uncached_hashes[i:i + batch_size]
            for i in range(0, total_to_embed, batch_size)
        ]
        num_batches = len(batches)
        embedded_count = 0
        last_batch_start_time: Optional[float] = None

        for batch_index, (current_batch_texts, current_batch_hashes) in enumerate(zip(batches, batch_hashes)):
            # If Gemini and multi-batch, wait for next minute window
            if provider == "gemini" and batch_index > 0 and last_batch_start_time is not None:
                elapsed = time.time() - last_batch_start_time
                wait_seconds = max(0.0, RATE_LIMIT_WINDOW_SECONDS - elapsed) + 1.0
                print(
                    f"  Batch {batch_index + 1}/{num_batches}: waiting {wait_seconds:.1f}s "
                    "for next minute window..."
                )
                if progress_callback:
                    progress_callback(
                        f"Embedding {embedded_count}/{total_to_embed}... Waiting for next minute window"
                    )

                if wait_seconds > 0:
                    time.sleep(wait_seconds)

            last_batch_start_time = time.time()

            # 4. On 429 or credit errors, don't retry; show "Embedding limit reached, try again later."
            try:
                batch_embeddings = active_embeddings.embed_documents(current_batch_texts)
            except Exception as e:
                if is_embedding_limit_error(e):
                    limit_msg = get_embedding_limit_message(provider)
                    print(f"  Embedding limit or credit error encountered: {e}")
                    raise EmbeddingLimitException(limit_msg) from None
                raise

            # Cache newly computed embeddings
            newly_cached = {
                chash: emb
                for chash, emb in zip(current_batch_hashes, batch_embeddings)
            }
            save_chunk_embeddings_to_cache(newly_cached, active_model)
            cached_embeddings.update(newly_cached)

            embedded_count += len(current_batch_texts)

            # 6. Show progress for multi-batch ingestion ("Embedding 32/64...")
            if num_batches > 1 and progress_callback:
                progress_callback(f"Embedding {embedded_count}/{total_to_embed}...")
            print(f"  Embedded {embedded_count}/{total_to_embed} chunks")
    else:
        print(f"  All chunks already embedded for model {active_model}. Skipping API calls.")

    # Assemble all embeddings in exact chunk order
    all_embeddings = [cached_embeddings[chash] for chash in chunk_hashes]
    chunk_ids = [f"{session_id}_chunk_{i}" for i in range(len(chunks))]
    chunk_texts = [chunk.page_content for chunk in chunks]
    chunk_metadatas = [
        {k: v for k, v in chunk.metadata.items() if v is not None}
        for chunk in chunks
    ]

    # 7. Don't change retriever or vector store logic: store in Chroma collection
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        collection_name=session_id,
        embedding_function=active_embeddings
    )

    # Add all documents and embeddings to Chroma
    store_batch_size = 100
    for i in range(0, len(chunks), store_batch_size):
        vectorstore._collection.add(
            ids=chunk_ids[i:i + store_batch_size],
            embeddings=all_embeddings[i:i + store_batch_size],
            metadatas=chunk_metadatas[i:i + store_batch_size],
            documents=chunk_texts[i:i + store_batch_size]
        )

    print(f"  Stored in collection: {session_id}")
    return len(chunks)
