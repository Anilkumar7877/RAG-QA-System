# 🚀 RAG Document Q&A System

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![Next.js](https://img.shields.io/badge/Next.js-Frontend-black)
![LangChain](https://img.shields.io/badge/LangChain-RAG-orange)
![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorDB-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

A production-grade **Retrieval-Augmented Generation (RAG)** application that enables users to upload PDF documents, interact with them through natural language conversations, view interactive concept mind-maps, and inspect topic-based summaries.

The system combines **hybrid lexical-semantic search**, **cross-encoder reranking**, **vector embeddings**, and **LLM-powered reasoning** to deliver accurate answers with **page-level citations**.

---

## 📸 Overview

Users can:

* Upload PDF documents
* Ask questions in natural language
* Receive context-aware answers with page-level citations
* Continue multi-turn conversations with isolated sessions
* **Interactive Concept Mind-Map:** Visualize relationships between terms, topics, and ideas.
* **Topic Summary Cards:** View a clean grid of synthesized topic breakdowns with key takeaways and page references.

---

## ⚡ Production-Grade Highlights (Recruiter Focus)
* **Response Caching (Zero Latency & Cost Optimization):** Automatically caches generated concept maps and topic summaries as session-based JSON. Duplicate visits load instantly, eliminating redundant LLM API calls and token consumption.
* **Global Model Caching:** Embeddings and retriever model instances are loaded once and globally cached in-memory, avoiding the expensive overhead of initializing weights on every incoming HTTP request.
* **Hybrid Retrieval (BM25 + Semantic Search):** Merges keyword-based BM25 lexical search with semantic dense vector search to capture both exact terminology and high-level concepts.
* **Cross-Encoder Re-ranking:** Integrates a secondary reranking step using the `ms-marco-MiniLM-L-6-v2` cross-encoder, optimizing retrieval precision before content reaches the LLM.

## 📊 RAG Evaluation & Metrics (Ragas Framework)
We benchmarked our RAG pipeline iterations using **Ragas** to ground design choices:

| Metric | Baseline | Hybrid Search | Re-ranked |
| :--- | :---: | :---: | :---: |
| **Faithfulness** (Factual alignment) | `81.5%` | **`100.0%`** | `86.7%` |
| **Context Precision** (Relevant context ranking) | `63.3%` | **`94.0%`** | `86.7%` |
| **Answer Relevancy** (Question focus) | **`73.6%`** | `69.2%` | `64.8%` |

---

## 🏗️ System Architecture

```text
                 ┌─────────────────────┐
                 │     Upload PDF      │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │      FastAPI        │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │      PyMuPDF        │
                 │   Extract Content   │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ Document Chunking   │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │ HuggingFace Embed   │
                 │ all-MiniLM-L6-v2    │
                 └──────────┬──────────┘
                            │
                            ▼
                 ┌─────────────────────┐
                 │      ChromaDB       │
                 │     Vector Store    │
                 └──────────┬──────────┘
                            │
 ────────────────────────────────────────────────────

User Question
      │
      ▼
Embed Query
      │
      ▼
Similarity Search (Top-K Chunks)
      │
      ▼
Gemini 2.5 Flash
      │
      ▼
Answer + Source Citations
      │
      ▼
Next.js Chat Interface
```

---

## ✨ Features

### 📄 PDF Intelligence
* Upload any text-based PDF
* Automatic document parsing
* Smart document chunking
* Metadata preservation

### 🔍 Semantic Search
* Vector-based retrieval
* Context-aware document understanding
* Top-K similarity search
* High-quality embedding generation

### 🤖 Conversational AI
* Powered by Gemini 2.5 Flash
* Multi-turn conversations
* Context retention
* Natural language responses

### 🧠 Concept & Topic Analytics
* **Visual Mind-Map:** An interactive concept hierarchy graph mapping topics to child concepts.
* **Sleek Summary Cards:** Glassmorphic layout showing concise summary paragraphs (1-2 sentences) and key bulleted takeaways (2-3 items of max 15 words) per major theme.

### 📌 Source Attribution
* Page-level citations
* Transparent answer generation
* Traceable document references

### 🔒 Session Isolation
* Independent document sessions
* No cross-document contamination
* Secure retrieval context

### 🧠 Conversation Memory
* Stores recent interactions
* Remembers last 4 exchanges
* Better contextual responses

---

## 🛠️ Tech Stack

| Category        | Technology                                                      |
| --------------- | --------------------------------------------------------------- |
| Frontend        | Next.js + Tailwind CSS                                          |
| Backend         | FastAPI                                                         |
| LLM & Fallbacks | Gemini & Gemma Fallback Chain (LangChain `with_fallbacks`)     |
| Framework       | LangChain LCEL                                                  |
| Embeddings      | HuggingFace `all-MiniLM-L6-v2`                                  |
| Vector Database | ChromaDB                                                        |
| PDF Processing  | PyMuPDF                                                         |
| Language        | Python                                                          |

---

## 📂 Project Structure

```text
rag-qa-system/
│
├── backend/
│   ├── ingest.py
│   ├── retriever.py
│   ├── hybrid_retriever.py
│   ├── reranker.py
│   ├── chain.py
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── app/
│   │   ├── page.tsx
│   │   ├── summary/[sessionId]/page.tsx
│   │   └── mindmap/[sessionId]/page.tsx
│   ├── public/
│   └── package.json
│
└── README.md
```

---

## ⚙️ Installation

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/rag-qa-system.git

cd rag-qa-system
```

---

## Backend Setup

### Create Virtual Environment

```bash
cd backend

python -m venv venv
```

### Activate Environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the `backend` or `frontend/api` folder:

```env
# Google AI Studio / Gemini API Key
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here

# LLM Fallback Chain Models (Exact Google AI Studio Model IDs)
GEMINI_MODEL_1=gemini-3.1-flash-lite
GEMINI_MODEL_2=gemini-3.5-flash-lite
GEMMA_MODEL_1=gemma-4-31b-it
GEMMA_MODEL_2=gemma-4-26b-a4b-it

# Hugging Face Access Token
HF_TOKEN=your_huggingface_token_here

# Embedding Provider: huggingface (default) or gemini
EMBEDDING_PROVIDER=huggingface

# Supabase Storage Configuration (Direct browser uploads up to 25 MB / 200 pages)
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your_supabase_service_role_key_here
SUPABASE_STORAGE_BUCKET=pdfs
```

#### Large PDF Support & Resumable Ingestion (Up to 200 Pages / 25 MB)
To bypass Vercel's ~4.5 MB request body limit and avoid function timeouts on large documents:
1. **Direct-to-Storage Upload**: The client gets a signed upload URL (`POST /api/upload-url`) and uploads the PDF directly from the browser to Supabase Storage via `XMLHttpRequest` with real-time `upload.onprogress` tracking (0-30%).
2. **Server-Side Parse & Chunk**: The server reads the file directly from storage, validates limits (max 200 pages, max 25 MB), skips empty pages, extracts 1200-character chunks (150 overlap, skips <100 chars), hashes each chunk (`sha256`), and persists them in SQLite with status `pending` (`POST /api/ingest/parse-and-chunk`, 30-40%).
3. **Resumable Batch Embedding Loop**: The frontend drives batch embedding calls in a loop (`POST /api/ingest/embed-batch`, 40-95%), embedding up to 80 chunks per call to stay well within Vercel's serverless execution limits.
4. **Resumability & Dedup**: Chunks are hashed (`sha256`) and cached. If an upload is interrupted or the page closes, re-uploading the same file resumes immediately from the last uncompleted chunk.
5. **Rate-Limit Safeguards**: On 429 quota exhaustion, the progress bar stops, turns red, and shows: `"Embedding limit reached. Try again in a minute."` with a **Retry** button that resumes from the exact chunk reached without re-uploading.

#### LLM Fallback Chain Architecture
To ensure high availability and resilience against 429 quota exhaustion, the app implements an automatic LLM fallback chain using LangChain's `with_fallbacks`:
1. **Primary Model**: `GEMINI_MODEL_1` (`gemini-3.1-flash-lite`, 500 requests/day).
2. **Fallback 1**: `GEMINI_MODEL_2` (`gemini-3.5-flash-lite`, 500 requests/day).
3. **Fallback 2**: `GEMMA_MODEL_1` (`gemma-4-31b-it`, 14,400 requests/day).
4. **Fallback 3**: `GEMMA_MODEL_2` (`gemma-4-26b-a4b-it`, 14,400 requests/day).

Key safeguards:
- **Instant Failover**: `max_retries=0` configured on each model so failover occurs immediately upon 429 / quota errors without backoff stalls.
- **Gemma Compatibility**: For Gemma models, system prompt instructions are merged directly into the human user message.
- **Token Rate Protection**: Retrieved document context is constrained to the top 4 chunks (`docs[:4]`) to strictly observe Gemma's 16K tokens/min throughput limit.
- **Execution Tracking**: The exact model that answers each question is logged to stdout (`[LLM] Question answered by model: ...`) and returned in the API response.
- **Graceful Failure**: If all models fail or exhaust their daily quotas, the user receives: `"All model limits reached. Please try again later."`

#### Vercel Environment Variables
When deploying to Vercel, configure the following in **Project Settings > Environment Variables**:
- `GOOGLE_API_KEY` or `GEMINI_API_KEY`: Your Google AI Studio API key.
- `GEMINI_MODEL_1`: `gemini-3.1-flash-lite` (default).
- `GEMINI_MODEL_2`: `gemini-3.5-flash-lite` (default).
- `GEMMA_MODEL_1`: `gemma-4-31b-it` (default).
- `GEMMA_MODEL_2`: `gemma-4-26b-a4b-it` (default).
- `HF_TOKEN`: Your Hugging Face user access token (used for Hugging Face Inference API embeddings with `sentence-transformers/all-MiniLM-L6-v2`, requiring zero PyTorch or heavy dependencies in the serverless bundle).
- `EMBEDDING_PROVIDER`: Set to `huggingface` (default) or `gemini`.
- `SUPABASE_URL`: Your Supabase project URL (e.g., `https://xyz.supabase.co`).
- `SUPABASE_SERVICE_ROLE_KEY`: Supabase service role key (enables signing direct client upload URLs).
- `SUPABASE_STORAGE_BUCKET`: Storage bucket name (default: `pdfs`).

### Start Backend Server

```bash
uvicorn main:app --reload
```

Backend runs on:

```text
http://localhost:8000
```

---

## Frontend Setup

```bash
cd frontend

npm install

npm run dev
```

Frontend runs on:

```text
http://localhost:3000
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
| ------ | --------- | ----------------------- |
| GET | `/health` | Server health check |
| POST | `/ingest` | Upload and index PDF |
| POST | `/query` | Query uploaded document |
| GET | `/mindmap/{session_id}` | Generate/fetch cached mind map JSON |
| GET | `/summary/{session_id}` | Generate/fetch cached summary JSON |

---

## 📈 RAG Pipeline

```text
PDF
 │
 ▼
Text Extraction
 │
 ▼
Chunking
 │
 ▼
Embeddings
 │
 ▼
ChromaDB Storage
 │
 ▼
User Query
 │
 ▼
Similarity Search & BM25 Keyword Hybrid Search
 │
 ▼
Cross-Encoder Reranking
 │
 ▼
Retrieved Context
 │
 ▼
Gemini 2.5 Flash
 │
 ▼
Answer + Citations
```

---

## 🧪 Evaluation & Benchmarking

The repository includes an automated evaluation suite to measure retrieval accuracy (Hit@3 and Hit@5), corpus ingestion statistics, and latency benchmarks across retrieval-only and end-to-end question answering.

### Running the Evaluation

To run the evaluation script:

```bash
python eval/run_eval.py
```

### Test Questions Dataset

The test suite evaluates queries defined in `eval/test_questions.json` with the following structure:

```json
[
  {
    "//": "NOTE: Fill in 30-50 real questions from your own documents.",
    "question": "What landmark event in 1886 is widely recognized as the birth of the modern automobile?",
    "expected_source": "automotive_comprehensive_guide.pdf",
    "expected_page": 0
  }
]
```

### Evaluation Output

The script outputs:
1. **Corpus Statistics**: Number of unique source documents, total indexed pages, and total text chunks stored in ChromaDB.
2. **Retrieval Accuracy**: Hit@3 and Hit@5 hit rates matching both expected document source and target page number, along with any missed questions.
3. **Latency Benchmarks**: `p50`, `p95`, and `mean` latency in milliseconds for both retrieval-only and end-to-end (retrieval + Gemini answer generation), excluding 3 initial warm-up queries.
4. **Persistent Export**: Writes a full timestamped breakdown to `eval/results.json`.

---

## 📜 License

This project is licensed under the MIT License.
