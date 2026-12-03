import os
import time
import json
import sqlite3
import hashlib
from typing import Callable, Optional, List, Dict, Any

from dotenv import load_dotenv
import fitz  # PyMuPDF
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
from storage import download_storage_file, MAX_FILE_SIZE_BYTES
from chunk_store import (
    save_chunks_for_session,
    get_pending_chunks,
    mark_chunks_done,
    get_session_chunk_progress
)

load_dotenv()
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", "backend", ".env"))

IS_VERCEL = os.getenv("VERCEL") is not None
CHROMA_PATH = "/tmp/chroma_db" if IS_VERCEL else os.getenv("CHROMA_PATH", "./chroma_db")
UPLOAD_DIR = "/tmp/data" if IS_VERCEL else os.getenv("UPLOAD_DIR", "../data")

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
MIN_CHUNK_CHAR_LEN = 100
MAX_PAGES_LIMIT = 200
MAX_CHUNK_COUNT = 1500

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
    """Retrieve already embedded vectors matching the requested model."""
    cache_path = get_cache_db_path()
    if not os.path.exists(cache_path) or not chunk_hashes:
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


def _add_chunks_to_chroma(
    session_id: str,
    chunks: List[Dict[str, Any]],
    vectors_by_hash: Dict[str, List[float]],
    embedding_function=None
):
    """Upsert pre-computed chunk embeddings into the session's Chroma collection."""
    if not chunks:
        return

    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        collection_name=session_id,
        embedding_function=embedding_function
    )
    batch_limit = 100
    for i in range(0, len(chunks), batch_limit):
        slice_chunks = chunks[i:i + batch_limit]
        vectorstore._collection.upsert(
            ids=[c["chunk_id"] for c in slice_chunks],
            embeddings=[vectors_by_hash[c["chunk_hash"]] for c in slice_chunks],
            metadatas=[{"page": c["page"], "source": c["source"]} for c in slice_chunks],
            documents=[c["content"] for c in slice_chunks]
        )


def parse_and_chunk_document(
    session_id: str,
    storage_path: str,
    storage_type: str,
    filename: str
) -> Dict[str, Any]:
    """Parse PDF from storage, enforce limits, chunk text, and persist to chunks store.

    Limits enforced:
    - Max 25 MB file size
    - Max 200 pages
    - Rejection message: 'PDF too large. Max 200 pages / 25 MB.'
    - Skips empty pages
    - Chunk size 1200 chars, overlap 150
    - Skips chunks under 100 chars
    - Hashes chunks (sha256) and marks already embedded chunks as 'done'
    """
    local_pdf_path = os.path.join(UPLOAD_DIR, f"{session_id}_{os.path.basename(filename)}")
    download_storage_file(storage_path, storage_type, local_pdf_path)

    # 1. Enforce 25 MB limit
    if os.path.getsize(local_pdf_path) > MAX_FILE_SIZE_BYTES:
        raise ValueError("PDF too large. Max 200 pages / 25 MB.")

    print(f"[Parse & Chunk] Reading {filename} ({session_id})...")
    doc = fitz.open(local_pdf_path)
    page_count = len(doc)
    print(f"  Loaded {page_count} pages")

    # 1. Enforce 200 pages limit
    if page_count > MAX_PAGES_LIMIT:
        doc.close()
        raise ValueError("PDF too large. Max 200 pages / 25 MB.")

    # 2. Extract non-empty pages
    valid_pages: List[Dict[str, Any]] = []
    for page_idx in range(page_count):
        page = doc[page_idx]
        text = page.get_text() or ""
        if text.strip():
            valid_pages.append({
                "page": page_idx + 1,
                "text": text
            })
    doc.close()

    if not valid_pages:
        raise ValueError(
            f"No text extracted from {filename}. "
            "PDF may be scanned or image-based."
        )

    # 3. Chunk text (1000-1500 characters, overlap 150)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    init_embedding_cache()
    active_model = get_embedding_model_name()

    chunks_data: List[Dict[str, Any]] = []
    chunk_counter = 0

    for page_item in valid_pages:
        split_texts = splitter.split_text(page_item["text"])
        for chunk_text in split_texts:
            cleaned_text = chunk_text.strip()
            # Skip chunks under 100 characters
            if len(cleaned_text) < MIN_CHUNK_CHAR_LEN:
                continue

            chunk_hash = compute_chunk_hash(cleaned_text)
            chunks_data.append({
                "chunk_index": chunk_counter,
                "chunk_id": f"{session_id}_chunk_{chunk_counter}",
                "chunk_hash": chunk_hash,
                "page": page_item["page"],
                "source": filename,
                "content": cleaned_text,
                "status": "pending"
            })
            chunk_counter += 1

    if not chunks_data:
        raise ValueError("No substantive text chunks extracted from document.")

    # Check cache for any already-embedded chunks (sha256)
    all_hashes = [c["chunk_hash"] for c in chunks_data]
    cached_vectors = get_cached_chunk_embeddings(all_hashes, active_model)

    # Add cached vectors into this session's Chroma collection before marking 'done'
    cached_chunks = [c for c in chunks_data if c["chunk_hash"] in cached_vectors]
    if cached_chunks:
        _add_chunks_to_chroma(session_id, cached_chunks, cached_vectors)
        for c in cached_chunks:
            c["status"] = "done"

    # Persist chunks to database (resumable)
    save_chunks_for_session(session_id, chunks_data)

    progress = get_session_chunk_progress(session_id)
    print(
        f"[Parse & Chunk Complete] Session: {session_id} | "
        f"Total chunks: {progress['total']} | "
        f"Pending: {progress['pending']} | "
        f"Already done: {progress['completed']}"
    )

    return {
        "session_id": session_id,
        "filename": filename,
        "total_chunks": progress["total"],
        "completed_chunks": progress["completed"],
        "pending_chunks": progress["pending"],
        "is_done": progress["is_done"]
    }


def embed_chunk_batch(session_id: str, batch_size: int = 80) -> Dict[str, Any]:
    """Embed up to `batch_size` pending chunks for the session, update status, and return progress."""
    init_embedding_cache()
    provider = get_embedding_provider()
    active_model = get_embedding_model_name(provider)
    active_embeddings = get_embeddings_model(provider)

    pending_chunks = get_pending_chunks(session_id, limit=batch_size)
    if not pending_chunks:
        progress = get_session_chunk_progress(session_id)
        progress["is_done"] = True
        progress["message"] = "Done"
        return progress

    batch_hashes = [c["chunk_hash"] for c in pending_chunks]
    cached_vectors = get_cached_chunk_embeddings(batch_hashes, active_model)

    # Find uncached chunks to send to the embedding API
    uncached_indices: List[int] = []
    uncached_texts: List[str] = []
    for idx, c in enumerate(pending_chunks):
        if c["chunk_hash"] not in cached_vectors:
            uncached_indices.append(idx)
            uncached_texts.append(c["content"])

    # Call embedding model for uncached chunks
    if uncached_texts:
        try:
            new_vectors = active_embeddings.embed_documents(uncached_texts)
        except Exception as e:
            if is_embedding_limit_error(e):
                print(f"[Embedding Error] Rate limit / quota reached: {e}")
                raise EmbeddingLimitException(EMBEDDING_LIMIT_MESSAGE) from None
            print(f"[Embedding Error] Failed to generate embeddings: {e}")
            raise

        new_cached: Dict[str, List[float]] = {}
        for uncached_idx, vector in zip(uncached_indices, new_vectors):
            chunk_hash = pending_chunks[uncached_idx]["chunk_hash"]
            new_cached[chunk_hash] = vector
            cached_vectors[chunk_hash] = vector

        save_chunk_embeddings_to_cache(new_cached, active_model)

    # Assemble all vectors and add to Chroma collection
    _add_chunks_to_chroma(session_id, pending_chunks, cached_vectors, active_embeddings)

    # Mark this batch's chunks as 'done'
    processed_indices = [c["chunk_index"] for c in pending_chunks]
    mark_chunks_done(session_id, processed_indices)

    progress = get_session_chunk_progress(session_id)
    progress["message"] = (
        f"Embedding {progress['completed']}/{progress['total']} chunks..."
        if not progress["is_done"] else "Done"
    )

    print(f"[Batch Embed] {session_id} -> {progress['message']}")
    return progress


def ingest_pdf(pdf_path: str, session_id: str, progress_callback: Optional[Callable[[str], None]] = None) -> int:
    """Legacy backward-compatible wrapper that parses and embeds all batches."""
    filename = os.path.basename(pdf_path)
    res = parse_and_chunk_document(
        session_id=session_id,
        storage_path=pdf_path,
        storage_type="local",
        filename=filename
    )

    while not res.get("is_done", False):
        if progress_callback:
            progress_callback(
                f"Embedding {res.get('completed_chunks', 0)}/{res.get('total_chunks', 0)}..."
            )
        batch_res = embed_chunk_batch(session_id, batch_size=80)
        if batch_res.get("is_done", False):
            break

    return res.get("total_chunks", 0)
