#!/usr/bin/env python3
"""
Per-PDF Evaluation Script for RAG-QA-System.

Matches real usage: evaluates one PDF at a time by loading only that PDF's collection.
Measures per PDF:
1. Document metadata: Page count and total chunk count in its collection.
2. Question count.
3. Retrieval accuracy: Hit@3 and Hit@5 percentages.
4. Latency: Retrieval-only (p50/p95) and end-to-end (retrieval + Gemini answer p50/p95).
   Runs 3 warm-up queries first and excludes them.
5. Overall average Hit@3 across all evaluated PDFs.
6. Saves detailed breakdown to eval/results.json.
"""

import os
import sys
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Locate directories relative to this script
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
BACKEND_DIR = PROJECT_ROOT / "backend"

# Ensure backend directory is in sys.path
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Ensure current working directory is backend for relative paths like './chroma_db'
os.chdir(BACKEND_DIR)

from dotenv import load_dotenv
load_dotenv(BACKEND_DIR / ".env")

import chromadb
from chain import ask, get_chain
from ingest import ingest_pdf


def compute_percentiles(values: List[float]) -> Tuple[float, float, float]:
    """Calculate p50, p95, and mean for a list of values."""
    if not values:
        return 0.0, 0.0, 0.0
    sorted_values = sorted(values)
    count = len(sorted_values)

    def get_percentile(data: List[float], percentile: float) -> float:
        if len(data) == 1:
            return data[0]
        rank = (len(data) - 1) * percentile
        lower_idx = int(rank)
        upper_idx = min(lower_idx + 1, len(data) - 1)
        weight = rank - lower_idx
        return data[lower_idx] * (1.0 - weight) + data[upper_idx] * weight

    p50_val = get_percentile(sorted_values, 0.50)
    p95_val = get_percentile(sorted_values, 0.95)
    mean_val = sum(sorted_values) / count
    return round(p50_val, 2), round(p95_val, 2), round(mean_val, 2)


def get_or_create_pdf_collection(
    source_pdf_filename: str,
    chroma_path: Path,
    data_dir: Path
) -> Tuple[str, int, int]:
    """
    Find existing collection for this PDF or ingest it into a fresh session collection.
    Returns: (session_id, page_count, chunk_count)
    """
    client = chromadb.PersistentClient(path=str(chroma_path))
    target_clean = source_pdf_filename.strip().lower()

    # Search existing collections for this PDF
    for col in client.list_collections():
        if col.count() > 0:
            sample = col.get(limit=1, include=["metadatas"])
            metas = sample.get("metadatas", [])
            if metas and metas[0]:
                src_raw = os.path.basename(metas[0].get("source", "")).strip().lower()
                if src_raw == target_clean or target_clean in src_raw or src_raw in target_clean:
                    chunk_count = col.count()
                    # Determine unique pages from collection
                    all_data = col.get(include=["metadatas"])
                    unique_pages = {
                        m.get("page")
                        for m in all_data.get("metadatas", [])
                        if m and m.get("page") is not None
                    }
                    page_count = len(unique_pages)
                    # If page count seems 0 or single, fall back to PyMuPDF if file exists
                    pdf_file_path = data_dir / source_pdf_filename
                    if pdf_file_path.exists():
                        try:
                            import fitz
                            doc = fitz.open(str(pdf_file_path))
                            page_count = doc.page_count
                            doc.close()
                        except Exception:
                            pass
                    return col.name, page_count, chunk_count

    # If not found in ChromaDB, ingest it
    pdf_file_path = data_dir / source_pdf_filename
    if not pdf_file_path.exists():
        raise FileNotFoundError(f"PDF file not found in data directory: {pdf_file_path}")

    session_id = f"eval_session_{uuid.uuid4().hex[:10]}"
    print(f"  • Collection not found for '{source_pdf_filename}'. Ingesting into new session '{session_id}'...")
    chunk_count = ingest_pdf(str(pdf_file_path), session_id)

    page_count = 1
    try:
        import fitz
        doc = fitz.open(str(pdf_file_path))
        page_count = doc.page_count
        doc.close()
    except Exception:
        pass

    return session_id, page_count, chunk_count


def load_test_questions(json_path: Path) -> List[Dict[str, Any]]:
    """Load test questions from JSON file."""
    if not json_path.exists():
        raise FileNotFoundError(f"Test questions file not found: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        item for item in data
        if isinstance(item, dict) and "question" in item and item.get("question")
    ]


def check_hit(retrieved_docs: List[Any], expected_source: str, expected_page: Any) -> bool:
    """Verify if any retrieved chunk matches expected_source and expected_page."""
    expected_src_clean = os.path.basename(expected_source).lower() if expected_source else ""
    expected_page_str = str(expected_page).strip() if expected_page is not None else ""

    for doc in retrieved_docs:
        meta = doc.metadata if hasattr(doc, "metadata") else {}
        doc_src = os.path.basename(meta.get("source", "")).lower()
        doc_page = str(meta.get("page", "")).strip()

        source_match = True
        if expected_src_clean:
            source_match = (expected_src_clean in doc_src) or (doc_src in expected_src_clean)

        page_match = True
        if expected_page_str != "":
            page_match = (doc_page == expected_page_str)

        if source_match and page_match:
            return True

    return False


def call_ask_with_retry(
    question_text: str,
    active_session_id: str,
    max_retries: int = 5,
    initial_delay_seconds: float = 4.0
) -> Tuple[Dict[str, Any], float]:
    """
    Execute ask measuring real end-to-end elapsed time using time.perf_counter().
    Includes exponential backoff retry for transient rate limits (429 / RESOURCE_EXHAUSTED).
    """
    delay = initial_delay_seconds
    for attempt in range(1, max_retries + 1):
        try:
            start_time = time.perf_counter()
            response = ask(question=question_text, session_id=active_session_id, restrict_to_pdf=True)
            end_time = time.perf_counter()
            elapsed_ms = (end_time - start_time) * 1000.0
            return response, elapsed_ms
        except Exception as exc:
            err_msg = str(exc)
            if "ResourceExhausted" in err_msg or "429" in err_msg or "quota" in err_msg.lower():
                if attempt == max_retries:
                    raise RuntimeError(f"Max retries exceeded for ask(): {err_msg}") from exc
                print(f"    [Rate limit 429] Waiting {delay:.1f}s before retrying (attempt {attempt}/{max_retries})...")
                time.sleep(delay)
                delay *= 1.5
            else:
                raise exc


def run_evaluation():
    print("=" * 100)
    print(" RAG-QA-System Per-PDF Isolated Evaluation Pipeline")
    print("=" * 100)
    timestamp_str = datetime.now().isoformat()

    chroma_db_dir = BACKEND_DIR / "chroma_db"
    data_dir = PROJECT_ROOT / "data"
    test_questions_file = SCRIPT_DIR / "test_questions.json"
    results_file = SCRIPT_DIR / "results.json"

    # 1. Load questions and group by expected_source
    all_questions = load_test_questions(test_questions_file)
    print(f"\n[1] Loaded {len(all_questions)} test questions from {test_questions_file.name}")

    grouped_questions: Dict[str, List[Dict[str, Any]]] = {}
    for q_item in all_questions:
        src = q_item.get("expected_source", "unknown")
        src_name = os.path.basename(src)
        grouped_questions.setdefault(src_name, []).append(q_item)

    print(f"  • Found {len(grouped_questions)} distinct PDF source group(s):")
    for src_name, q_list in grouped_questions.items():
        print(f"    - {src_name}: {len(q_list)} questions")

    pdf_evaluation_summaries: List[Dict[str, Any]] = []

    # 2. Evaluate each PDF in its own isolated collection
    for pdf_idx, (source_pdf, questions_list) in enumerate(grouped_questions.items(), 1):
        print("\n" + "-" * 100)
        print(f"[{pdf_idx}/{len(grouped_questions)}] Evaluating PDF: {source_pdf}")
        print("-" * 100)

        # Find or create isolated collection for this PDF
        session_id, page_count, chunk_count = get_or_create_pdf_collection(
            source_pdf_filename=source_pdf,
            chroma_path=chroma_db_dir,
            data_dir=data_dir
        )
        print(f"  • Active Session Collection: '{session_id}'")
        print(f"  • PDF Pages: {page_count} | Chunks in Collection: {chunk_count} | Questions: {len(questions_list)}")

        # Initialize retriever and chain bound strictly to this PDF's collection
        retriever, _ = get_chain(session_id=session_id)

        # Run 3 warm-up queries on this collection
        print("\n  • Running 3 warm-up queries (excluded from latency metrics)...")
        warmup_query = questions_list[0]["question"]
        for w_idx in range(1, 4):
            _ = retriever.invoke(warmup_query)
            _, _ = call_ask_with_retry(warmup_query, session_id)
            time.sleep(2)
        print("  • Warm-up complete.")

        # Benchmark questions
        print(f"\n  • Evaluating {len(questions_list)} questions against {source_pdf}...")
        hits_3 = 0
        hits_5 = 0
        missed_3 = []
        missed_5 = []
        ret_latencies_ms: List[float] = []
        e2e_latencies_ms: List[float] = []
        q_results: List[Dict[str, Any]] = []

        for q_idx, item in enumerate(questions_list, 1):
            q_text = item["question"]
            exp_src = item.get("expected_source", "")
            exp_pg = item.get("expected_page")

            # Measure retrieval-only latency
            t_ret_0 = time.perf_counter()
            retrieved_k5 = retriever.invoke(q_text)
            t_ret_1 = time.perf_counter()
            ret_ms = (t_ret_1 - t_ret_0) * 1000.0
            ret_latencies_ms.append(ret_ms)

            docs_3 = retrieved_k5[:3]
            docs_5 = retrieved_k5[:5]

            hit_3 = check_hit(docs_3, exp_src, exp_pg)
            hit_5 = check_hit(docs_5, exp_src, exp_pg)

            if hit_3:
                hits_3 += 1
            else:
                missed_3.append({"question": q_text, "expected_page": exp_pg})

            if hit_5:
                hits_5 += 1
            else:
                missed_5.append({"question": q_text, "expected_page": exp_pg})

            # Measure end-to-end latency (retrieval + Gemini answer)
            e2e_resp, e2e_ms = call_ask_with_retry(
                question_text=q_text,
                active_session_id=session_id
            )
            e2e_latencies_ms.append(e2e_ms)

            print(f"    [{q_idx:02d}/{len(questions_list):02d}] Hit@3: {'YES' if hit_3 else 'NO '} | Hit@5: {'YES' if hit_5 else 'NO '} | "
                  f"Ret: {ret_ms:6.1f}ms | E2E: {e2e_ms:6.1f}ms | Exp Pg: {exp_pg} | Q: \"{q_text[:50]}...\"")

            q_results.append({
                "index": q_idx,
                "question": q_text,
                "expected_source": exp_src,
                "expected_page": exp_pg,
                "hit_at_3": hit_3,
                "hit_at_5": hit_5,
                "retrieval_latency_ms": round(ret_ms, 2),
                "end_to_end_latency_ms": round(e2e_ms, 2)
            })

            time.sleep(2)  # Avoid bursting Gemini free-tier RPM limit

        num_q = len(questions_list)
        hit3_pct = round((hits_3 / num_q) * 100, 2)
        hit5_pct = round((hits_5 / num_q) * 100, 2)

        ret_p50, ret_p95, ret_mean = compute_percentiles(ret_latencies_ms)
        e2e_p50, e2e_p95, e2e_mean = compute_percentiles(e2e_latencies_ms)

        pdf_summary = {
            "source_pdf": source_pdf,
            "session_id": session_id,
            "page_count": page_count,
            "chunk_count": chunk_count,
            "question_count": num_q,
            "hit_at_3_count": hits_3,
            "hit_at_3_pct": hit3_pct,
            "hit_at_5_count": hits_5,
            "hit_at_5_pct": hit5_pct,
            "missed_at_3": missed_3,
            "missed_at_5": missed_5,
            "retrieval_latency_ms": {
                "p50": ret_p50,
                "p95": ret_p95,
                "mean": ret_mean,
                "raw": ret_latencies_ms
            },
            "end_to_end_latency_ms": {
                "p50": e2e_p50,
                "p95": e2e_p95,
                "mean": e2e_mean,
                "raw": e2e_latencies_ms
            },
            "questions": q_results
        }
        pdf_evaluation_summaries.append(pdf_summary)

    # 3. Compute overall average Hit@3
    overall_total_q = sum(item["question_count"] for item in pdf_evaluation_summaries)
    overall_hits_3 = sum(item["hit_at_3_count"] for item in pdf_evaluation_summaries)
    overall_avg_hit_3 = round((overall_hits_3 / overall_total_q) * 100, 2) if overall_total_q else 0.0

    # 4. Print Summary Table
    print("\n" + "=" * 105)
    print(f"{'PER-PDF EVALUATION SUMMARY TABLE':^105}")
    print("=" * 105)

    header = (
        f"| {'PDF Source':<32} | {'Pages':>5} | {'Chunks':>6} | {'Qs':>3} | "
        f"{'Hit@3':>7} | {'Hit@5':>7} | {'Ret p50':>9} | {'Ret p95':>9} | {'E2E p50':>9} | {'E2E p95':>9} |"
    )
    separator = "|" + "-" * 34 + "|" + "-" * 7 + "|" + "-" * 8 + "|" + "-" * 5 + "|" + "-" * 9 + "|" + "-" * 9 + "|" + "-" * 11 + "|" + "-" * 11 + "|" + "-" * 11 + "|" + "-" * 11 + "|"
    print(header)
    print(separator)

    for s in pdf_evaluation_summaries:
        # Shorten PDF name if needed
        disp_name = s["source_pdf"]
        if len(disp_name) > 32:
            disp_name = disp_name[:29] + "..."
        row = (
            f"| {disp_name:<32} | {s['page_count']:>5} | {s['chunk_count']:>6} | {s['question_count']:>3} | "
            f"{s['hit_at_3_pct']:>6.1f}% | {s['hit_at_5_pct']:>6.1f}% | "
            f"{s['retrieval_latency_ms']['p50']:>7.1f}ms | {s['retrieval_latency_ms']['p95']:>7.1f}ms | "
            f"{s['end_to_end_latency_ms']['p50']:>7.1f}ms | {s['end_to_end_latency_ms']['p95']:>7.1f}ms |"
        )
        print(row)

    print(separator)
    print(f"\n  ⭐ Overall Average Hit@3 Across All Documents: {overall_avg_hit_3}% ({overall_hits_3}/{overall_total_q} questions)")
    print("=" * 105)

    # 5. Save results to eval/results.json
    results_payload = {
        "timestamp": timestamp_str,
        "overall_average_hit_at_3": overall_avg_hit_3,
        "total_documents_evaluated": len(pdf_evaluation_summaries),
        "total_questions_evaluated": overall_total_q,
        "per_pdf_results": pdf_evaluation_summaries
    }

    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    print(f"\n[Saved] Detailed per-PDF results written to {results_file}")

    root_eval_dir = PROJECT_ROOT.parent / "eval"
    if root_eval_dir.exists():
        with open(root_eval_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(results_payload, f, indent=2)


if __name__ == "__main__":
    run_evaluation()
