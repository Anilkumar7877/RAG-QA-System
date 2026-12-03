import os
import re
import json
import uuid
import shutil
import asyncio
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from pydantic import BaseModel
from dotenv import load_dotenv

from ingest import (
    ingest_pdf,
    parse_and_chunk_document,
    embed_chunk_batch,
    EmbeddingLimitException,
    EMBEDDING_LIMIT_MESSAGE,
    is_embedding_limit_error
)
from storage import create_signed_upload_url, download_storage_file, is_supabase_configured, MAX_FILE_SIZE_BYTES
from embeddings import (
    get_embedding_provider,
    get_embedding_model_name
)
from chain import ask

load_dotenv()

app = FastAPI(title="RAG Document Q&A API")

# Dynamic CORS Configuration based on environment variable
allowed_origins_str = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
allowed_origins = [origin.strip() for origin in allowed_origins_str.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# On Vercel, we can only write to /tmp
IS_VERCEL = os.getenv("VERCEL") is not None
UPLOAD_DIR = "/tmp/data" if IS_VERCEL else os.getenv("UPLOAD_DIR", "../data")
CHROMA_PATH = "/tmp/chroma_db" if IS_VERCEL else os.getenv("CHROMA_PATH", "./chroma_db")

os.makedirs(UPLOAD_DIR, exist_ok=True)


class QueryRequest(BaseModel):
    question: str
    session_id: str
    chat_history: list = []
    restrict_to_pdf: bool = True


class QueryResponse(BaseModel):
    answer: str
    sources: list
    model: Optional[str] = None


class UploadUrlRequest(BaseModel):
    filename: str
    file_size: int


class ParseChunkRequest(BaseModel):
    session_id: str
    storage_path: str
    storage_type: str
    filename: str


class EmbedBatchRequest(BaseModel):
    session_id: str
    batch_size: Optional[int] = 80


@app.get("/api/health")
@app.get("/health")
def health():
    return {"status": "ok", "vercel": IS_VERCEL}


@app.post("/upload-url")
@app.post("/api/upload-url")
async def get_upload_url(request: UploadUrlRequest):
    if not request.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    if request.file_size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="PDF too large. Max 200 pages / 25 MB.")

    session_id = f"session_{uuid.uuid4().hex[:12]}"
    try:
        url_data = create_signed_upload_url(
            filename=request.filename,
            session_id=session_id,
            file_size=request.file_size
        )
        return url_data
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"[Storage Error] Failed to generate upload URL: {e}")
        raise HTTPException(status_code=500, detail="Failed to initialize upload")


@app.post("/upload-direct")
@app.post("/api/upload-direct")
async def upload_direct(
    file: UploadFile = File(...),
    session_id: str = Query(...),
    filename: Optional[str] = Query(None)
):
    target_name = filename or file.filename
    clean_name = os.path.basename(target_name).replace(" ", "_")
    target_path = os.path.join(UPLOAD_DIR, f"{session_id}_{clean_name}")
    try:
        with open(target_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        return {
            "status": "success",
            "session_id": session_id,
            "filename": clean_name,
            "storage_path": target_path
        }
    except Exception as e:
        print(f"[Upload Error] Direct upload failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to save uploaded file")


@app.post("/ingest/parse-and-chunk")
@app.post("/api/ingest/parse-and-chunk")
async def parse_and_chunk(request: ParseChunkRequest):
    try:
        result = parse_and_chunk_document(
            session_id=request.session_id,
            storage_path=request.storage_path,
            storage_type=request.storage_type,
            filename=request.filename
        )
        return result
    except ValueError as e:
        error_msg = str(e)
        if "too large" in error_msg.lower():
            raise HTTPException(status_code=400, detail="PDF too large. Max 200 pages / 25 MB.")
        raise HTTPException(status_code=422, detail=error_msg)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[Parse & Chunk Error] Failed processing {request.filename} (storage_type={request.storage_type}): {e}")
        raise HTTPException(status_code=500, detail="Failed to parse document. Please try again.")


@app.post("/ingest/embed-batch")
@app.post("/api/ingest/embed-batch")
async def embed_batch(request: EmbedBatchRequest):
    try:
        result = embed_chunk_batch(
            session_id=request.session_id,
            batch_size=request.batch_size or 80
        )
        return result
    except EmbeddingLimitException:
        raise HTTPException(status_code=429, detail=EMBEDDING_LIMIT_MESSAGE)
    except Exception as e:
        if is_embedding_limit_error(e):
            raise HTTPException(status_code=429, detail=EMBEDDING_LIMIT_MESSAGE)
        print(f"[Embed Batch Error] Session {request.session_id} error: {e}")
        raise HTTPException(status_code=500, detail="Failed to embed document chunks")


@app.post("/api/ingest")
@app.post("/ingest")
async def ingest(file: UploadFile = File(...), stream: bool = Query(False)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Unique session per upload
    session_id = f"session_{uuid.uuid4().hex[:12]}"
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    if stream:
        async def stream_generator():
            progress_queue = asyncio.Queue()
            running_loop = asyncio.get_running_loop()

            def progress_callback(message: str):
                running_loop.call_soon_threadsafe(
                    progress_queue.put_nowait,
                    {"type": "progress", "message": message}
                )

            def run_worker():
                try:
                    chunk_count = ingest_pdf(
                        file_path,
                        session_id,
                        progress_callback=progress_callback
                    )
                    running_loop.call_soon_threadsafe(
                        progress_queue.put_nowait,
                        {
                            "type": "done",
                            "message": f"Successfully ingested {file.filename}",
                            "chunks": chunk_count,
                            "filename": file.filename,
                            "session_id": session_id
                        }
                    )
                except EmbeddingLimitException:
                    running_loop.call_soon_threadsafe(
                        progress_queue.put_nowait,
                        {"type": "error", "message": EMBEDDING_LIMIT_MESSAGE}
                    )
                except ValueError as e:
                    running_loop.call_soon_threadsafe(
                        progress_queue.put_nowait,
                        {"type": "error", "message": str(e)}
                    )
                except Exception as e:
                    if is_embedding_limit_error(e):
                        error_msg = EMBEDDING_LIMIT_MESSAGE
                    else:
                        error_msg = "Failed to process document. Please try again."
                    running_loop.call_soon_threadsafe(
                        progress_queue.put_nowait,
                        {"type": "error", "message": error_msg}
                    )

            running_loop.run_in_executor(None, run_worker)

            while True:
                item = await progress_queue.get()
                yield json.dumps(item) + "\n"
                if item["type"] in ("done", "error"):
                    break

        return StreamingResponse(
            stream_generator(),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no"
            }
        )

    # Non-streaming processing
    try:
        chunk_count = ingest_pdf(file_path, session_id)
    except EmbeddingLimitException:
        raise HTTPException(status_code=429, detail=EMBEDDING_LIMIT_MESSAGE)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        if is_embedding_limit_error(e):
            raise HTTPException(status_code=429, detail=EMBEDDING_LIMIT_MESSAGE)
        raise HTTPException(status_code=500, detail="Failed to process document. Please try again.")

    return {
        "message": f"Successfully ingested {file.filename}",
        "chunks": chunk_count,
        "filename": file.filename,
        "session_id": session_id
    }


@app.post("/api/query", response_model=QueryResponse)
@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    if not request.session_id:
        raise HTTPException(status_code=400, detail="No document uploaded. Please upload a PDF first.")

    try:
        result = ask(
            question=request.question,
            session_id=request.session_id,
            chat_history=request.chat_history,
            restrict_to_pdf=request.restrict_to_pdf
        )
        return result
    except Exception as e:
        if is_embedding_limit_error(e):
            raise HTTPException(status_code=429, detail=EMBEDDING_LIMIT_MESSAGE)
        raise HTTPException(status_code=500, detail="Error answering question")


@app.get("/api/stats/{session_id}")
@app.get("/stats/{session_id}")
async def stats(session_id: str):
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    filename = ""
    try:
        collection = client.get_collection(session_id)
        chunk_count = collection.count()
        sample = collection.get(limit=1)
        if sample and sample["metadatas"] and len(sample["metadatas"]) > 0:
            source_path = sample["metadatas"][0].get("source", "")
            filename = os.path.basename(source_path)
    except Exception as e:
        print("Error fetching stats:", e)
        chunk_count = 0

    provider = get_embedding_provider()
    embedding_desc = (
        "Google Gemini (gemini-embedding-001)"
        if provider == "gemini"
        else "Hugging Face (sentence-transformers/all-MiniLM-L6-v2)"
    )

    return {
        "session_id": session_id,
        "filename": filename,
        "chunks": chunk_count,
        "retrieval_mode": "Hybrid BM25 + Semantic",
        "reranking": "Cross-Encoder (ms-marco-MiniLM-L-6-v2)",
        "embedding_model": embedding_desc,
        "llm": "Gemini & Gemma Fallback Chain",
        "ragas_baseline": {
            "faithfulness": 0.815,
            "answer_relevancy": 0.736,
            "context_precision": 0.633
        }
    }


@app.get("/api/document/{filename}")
@app.get("/document/{filename}")
async def get_document(filename: str, session_id: Optional[str] = Query(None)):
    clean_name = os.path.basename(filename)
    candidates = []
    if session_id:
        candidates.append(os.path.join(UPLOAD_DIR, f"{session_id}_{clean_name}"))
        candidates.append(os.path.join(UPLOAD_DIR, f"{session_id}_{clean_name.replace(' ', '_')}"))
    candidates.append(os.path.join(UPLOAD_DIR, clean_name))

    for candidate in candidates:
        if os.path.exists(candidate):
            return FileResponse(candidate, media_type="application/pdf")

    if session_id and is_supabase_configured():
        storage_name = clean_name.replace(" ", "_")
        local_dest = os.path.join(UPLOAD_DIR, f"{session_id}_{storage_name}")
        try:
            download_storage_file(f"{session_id}/{storage_name}", "supabase", local_dest)
            if os.path.exists(local_dest):
                return FileResponse(local_dest, media_type="application/pdf")
        except Exception as e:
            print(f"[Document Fetch Error] Failed to fetch from Supabase storage: {e}")

    raise HTTPException(status_code=404, detail="File not found")


@app.get("/api/mindmap/{session_id}")
@app.get("/mindmap/{session_id}")
async def mindmap(session_id: str):
    # Check cache first to avoid redundant LLM calls
    cache_path = os.path.join(UPLOAD_DIR, f"cache_mindmap_{session_id}.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print("Cache read error:", e)

    import chromadb
    from langchain_google_genai import ChatGoogleGenerativeAI

    # Get all chunks from this session
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        collection = client.get_collection(session_id)
        data = collection.get(limit=20)  # first 20 chunks enough for topics
        chunks_text = "\n\n".join(data["documents"])
    except Exception as e:
        raise HTTPException(status_code=404, detail="Session not found")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.3
    )

    prompt = f"""Analyze the following document content and extract a knowledge graph.
Return ONLY a valid JSON object with this exact structure, no markdown, no explanation:
{{
  "title": "Main topic of the document",
  "nodes": [
    {{"id": "1", "label": "Main Topic", "type": "root"}},
    {{"id": "2", "label": "Subtopic 1", "type": "topic"}},
    {{"id": "3", "label": "Concept A", "type": "concept"}}
  ],
  "edges": [
    {{"source": "1", "target": "2", "label": "contains"}},
    {{"source": "2", "target": "3", "label": "includes"}}
  ]
}}

Rules:
- 1 root node (the main topic)
- 5-8 topic nodes (major sections/themes)
- 8-15 concept nodes (specific ideas, terms, techniques)
- edges showing relationships between them
- keep labels short (2-4 words max)

Document content:
{chunks_text[:3000]}
"""

    try:
        response = llm.invoke(prompt).content
    except Exception as e:
        if is_embedding_limit_error(e):
            raise HTTPException(status_code=429, detail=EMBEDDING_LIMIT_MESSAGE)
        raise HTTPException(status_code=500, detail="Failed to generate mind map")

    # Clean response — robustly extract JSON block if present
    clean = response.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean)
    if match:
        clean = match.group(1).strip()
    else:
        # Fallback to outer-most curly braces
        match = re.search(r"(\{[\s\S]*\})", clean)
        if match:
            clean = match.group(1).strip()

    try:
        graph = json.loads(clean)
        # Cache the generated mind map
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(graph, f, ensure_ascii=False)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Failed to parse mind map from LLM")

    return graph


@app.get("/api/summary/{session_id}")
@app.get("/summary/{session_id}")
async def summary(session_id: str):
    # Check cache first to avoid redundant LLM calls
    cache_path = os.path.join(UPLOAD_DIR, f"cache_summary_{session_id}.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print("Cache read error:", e)

    import chromadb
    from langchain_google_genai import ChatGoogleGenerativeAI

    # Get all chunks from this session
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        collection = client.get_collection(session_id)
        data = collection.get(limit=20)  # first 20 chunks enough for core topics

        formatted_chunks = []
        for idx, doc_text in enumerate(data["documents"]):
            page = data["metadatas"][idx].get("page", "?") if data["metadatas"] else "?"
            display_page = page + 1 if isinstance(page, int) else page
            formatted_chunks.append(f"[Page {display_page}]: {doc_text}")

        chunks_text = "\n\n".join(formatted_chunks)
    except Exception as e:
        raise HTTPException(status_code=404, detail="Session not found")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.3
    )

    prompt = f"""Analyze the following document content and extract a list of 4 to 6 major topics.
For each topic, provide a highly concise summary (1-2 sentences maximum, under 30 words) and 2 to 3 brief key points (takeaways under 15 words each).

Return ONLY a valid JSON object with this exact structure, no markdown, no explanation:
{{
  "title": "Main title/topic of the document",
  "topics": [
    {{
      "topic": "Name of the Topic",
      "summary": "Concise high-level summary (1-2 sentences, max 30 words)",
      "key_points": [
        "Short critical takeaway (max 15 words)",
        "Another short takeaway"
      ],
      "page_references": [1, 2]
    }}
  ]
}}

Document content:
{chunks_text[:4000]}
"""

    try:
        response = llm.invoke(prompt).content
    except Exception as e:
        if is_embedding_limit_error(e):
            raise HTTPException(status_code=429, detail=EMBEDDING_LIMIT_MESSAGE)
        raise HTTPException(status_code=500, detail="Failed to generate document summary")

    clean = response.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean)
    if match:
        clean = match.group(1).strip()
    else:
        match = re.search(r"(\{[\s\S]*\})", clean)
        if match:
            clean = match.group(1).strip()

    try:
        result = json.loads(clean)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Failed to parse document summary from LLM")

    return result
