import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import chromadb
from datasets import Dataset
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithoutReference,
    ResponseRelevancy,
)
from ragas.run_config import RunConfig

# Local application imports
from chain import STRICT_PROMPT_TEMPLATE, format_docs, get_chain
from hybrid_retriever import get_hybrid_retriever
from ingest import ingest_pdf
from reranker import RerankingRetriever

# Directory setup
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
EVAL_DIR = PROJECT_ROOT / "eval"

# Ensure backend directory is in sys.path and set as cwd
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
os.chdir(BACKEND_DIR)

load_dotenv(BACKEND_DIR / ".env")

# Cache global embedding model for Chroma
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def find_or_ingest_collection(source_pdf: str, chroma_path: Path, data_dir: Path) -> str:
    """Find existing collection for this PDF or ingest into new session collection."""
    client = chromadb.PersistentClient(path=str(chroma_path))
    target_clean = source_pdf.strip().lower()

    for col in client.list_collections():
        if col.count() > 0:
            sample = col.get(limit=1, include=["metadatas"])
            metas = sample.get("metadatas", [])
            if metas and metas[0]:
                src_raw = os.path.basename(metas[0].get("source", "")).strip().lower()
                if src_raw == target_clean or target_clean in src_raw or src_raw in target_clean:
                    return col.name

    pdf_file_path = data_dir / source_pdf
    if not pdf_file_path.exists():
        raise FileNotFoundError(f"PDF file not found in data directory: {pdf_file_path}")

    import uuid
    session_id = f"eval_ragas_{uuid.uuid4().hex[:10]}"
    print(f"  • Collection not found for '{source_pdf}'. Ingesting into session '{session_id}'...")
    ingest_pdf(str(pdf_file_path), session_id)
    return session_id


def load_test_questions(json_path: Path) -> Dict[str, List[str]]:
    """Load test questions grouped by expected source PDF."""
    if not json_path.exists():
        # Fallback to project root's sibling eval folder if needed
        alt_path = PROJECT_ROOT.parent / "eval" / json_path.name
        if alt_path.exists():
            json_path = alt_path
        else:
            raise FileNotFoundError(f"Questions file not found: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    grouped: Dict[str, List[str]] = {}
    for item in data:
        if isinstance(item, dict) and "question" in item:
            src = os.path.basename(item.get("expected_source", ""))
            grouped.setdefault(src, []).append(item["question"])
    return grouped


def get_pipeline_retrievers(session_id: str):
    """
    Returns retrievers for the three pipelines:
    1. baseline: semantic Chroma retriever (k=5)
    2. hybrid: BM25 + Chroma ensemble retriever (k=5)
    3. reranked: cross-encoder reranked retriever (candidate k=15 -> top_k=6)
    """
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings_model,
        collection_name=session_id
    )
    baseline_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    hybrid_retriever, _ = get_hybrid_retriever(session_id, k=5)
    reranked_retriever, _ = get_chain(session_id)

    return {
        "baseline": baseline_retriever,
        "hybrid": hybrid_retriever,
        "reranked": reranked_retriever,
    }


def generate_pipeline_responses(
    retriever: Any,
    llm_chain: Any,
    questions: List[str]
) -> Tuple[List[str], List[List[str]]]:
    """Retrieve contexts and generate answers for each question."""
    answers = []
    contexts = []

    for q in questions:
        source_docs = retriever.invoke(q)
        source_docs = sorted(
            source_docs,
            key=lambda d: d.metadata.get("page", 0) if isinstance(d.metadata.get("page"), int) else 0
        )
        context_str = format_docs(source_docs)
        
        # Robust invocation with retry for free-tier rate limits
        for attempt in range(6):
            try:
                answer = llm_chain.invoke({"context": context_str, "question": q})
                break
            except Exception as e:
                err_str = str(e)
                if "RESOURCE_EXHAUSTED" in err_str or "429" in err_str:
                    wait_time = 15 * (attempt + 1)
                    print(f"      [RPM limit reached during generation. Sleeping {wait_time}s...]")
                    time.sleep(wait_time)
                else:
                    raise e
        else:
            answer = llm_chain.invoke({"context": context_str, "question": q})

        answers.append(answer)
        contexts.append([doc.page_content for doc in source_docs])
        time.sleep(4)  # avoid free tier Gemini RPM limits

    return answers, contexts


def run_evaluation():
    print("=" * 90)
    print(" RAGAS Multi-Pipeline Fair Evaluation (Baseline vs Hybrid vs Re-ranked)")
    print("=" * 90)

    chroma_path = BACKEND_DIR / "chroma_db"
    data_dir = PROJECT_ROOT / "data"
    test_questions_file = EVAL_DIR / "test_questions.json"

    # Evaluation LLM & Embeddings for Ragas
    evaluator_model_name = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    evaluator_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=evaluator_model_name,
            api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0,
            max_retries=10,
        )
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    )

    # Generation Chain used identically for pipeline question answering
    gen_llm = ChatGoogleGenerativeAI(
        model=evaluator_model_name,
        api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.2,
        max_retries=10,
    )
    prompt = PromptTemplate(
        template=STRICT_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )
    llm_chain = prompt | gen_llm | StrOutputParser()

    # Load 36 test questions grouped by PDF
    grouped_questions = load_test_questions(test_questions_file)
    print(f"\nLoaded {sum(len(qs) for qs in grouped_questions.values())} questions across {len(grouped_questions)} document(s):")
    for pdf_name, qs in grouped_questions.items():
        print(f"  • {pdf_name}: {len(qs)} questions")

    pipelines = ["baseline", "hybrid", "reranked"]
    metrics_list = [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithoutReference(),
    ]
    run_config = RunConfig(max_workers=1)

    # Store results per PDF per pipeline
    per_pdf_results: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for pdf_idx, (pdf_name, questions) in enumerate(grouped_questions.items(), 1):
        print(f"\n[{pdf_idx}/{len(grouped_questions)}] Evaluating PDF: {pdf_name} ({len(questions)} questions)")
        session_id = find_or_ingest_collection(pdf_name, chroma_path, data_dir)
        print(f"  Collection: {session_id}")

        retrievers = get_pipeline_retrievers(session_id)
        per_pdf_results[pdf_name] = {}

        for p_name in pipelines:
            print(f"  --> Pipeline: {p_name} ...")
            answers, contexts = generate_pipeline_responses(
                retriever=retrievers[p_name],
                llm_chain=llm_chain,
                questions=questions
            )

            dataset = Dataset.from_dict({
                "user_input": questions,
                "response": answers,
                "retrieved_contexts": contexts,
            })

            eval_res = evaluate(
                dataset=dataset,
                metrics=metrics_list,
                llm=evaluator_llm,
                embeddings=evaluator_embeddings,
                run_config=run_config,
            )

            df = eval_res.to_pandas()
            mean_dict = df.select_dtypes(include=["number"]).mean().to_dict()

            faithfulness = round(float(mean_dict.get("faithfulness", 0.0)), 4)
            relevancy = round(float(mean_dict.get("answer_relevancy", 0.0)), 4)
            precision = round(float(mean_dict.get("llm_context_precision_without_reference", 0.0)), 4)

            per_pdf_results[pdf_name][p_name] = {
                "question_count": len(questions),
                "faithfulness": faithfulness,
                "context_precision": precision,
                "answer_relevancy": relevancy,
            }
            print(f"      Faithfulness: {faithfulness:.4f} | Context Precision: {precision:.4f} | Relevancy: {relevancy:.4f}")

    # Compute overall averaged scores per pipeline
    overall_averages: Dict[str, Dict[str, Any]] = {}
    for p_name in pipelines:
        total_q = sum(per_pdf_results[pdf][p_name]["question_count"] for pdf in per_pdf_results)
        weighted_faith = sum(
            per_pdf_results[pdf][p_name]["faithfulness"] * per_pdf_results[pdf][p_name]["question_count"]
            for pdf in per_pdf_results
        ) / total_q
        weighted_prec = sum(
            per_pdf_results[pdf][p_name]["context_precision"] * per_pdf_results[pdf][p_name]["question_count"]
            for pdf in per_pdf_results
        ) / total_q
        weighted_rel = sum(
            per_pdf_results[pdf][p_name]["answer_relevancy"] * per_pdf_results[pdf][p_name]["question_count"]
            for pdf in per_pdf_results
        ) / total_q

        overall_averages[p_name] = {
            "question_count": total_q,
            "faithfulness": round(weighted_faith, 4),
            "context_precision": round(weighted_prec, 4),
            "answer_relevancy": round(weighted_rel, 4),
        }

    # Save to ragas_scores_comparison.json
    output_payload = {
        "summary": overall_averages,
        "per_pdf": per_pdf_results,
    }

    out_file = BACKEND_DIR / "ragas_scores_comparison.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)
    print(f"\n[Saved] Detailed comparison written to {out_file}")

    # Print comparison table: rows = pipelines, columns = metrics, with N shown
    print("\n" + "=" * 80)
    print(f"{'RAGAS PIPELINE COMPARISON TABLE (OVERALL)':^80}")
    print("=" * 80)
    header = f"| {'Pipeline':<14} | {'N':>4} | {'Faithfulness':>14} | {'Context Precision':>18} | {'Answer Relevancy':>16} |"
    sep = "|" + "-" * 16 + "|" + "-" * 6 + "|" + "-" * 16 + "|" + "-" * 20 + "|" + "-" * 18 + "|"
    print(header)
    print(sep)
    for p_name in pipelines:
        stats = overall_averages[p_name]
        row = (
            f"| {p_name:<14} | {stats['question_count']:>4} | "
            f"{stats['faithfulness']:>13.4f}  | "
            f"{stats['context_precision']:>17.4f}  | "
            f"{stats['answer_relevancy']:>15.4f}  |"
        )
        print(row)
    print(sep)
    print("=" * 80 + "\n")

    return output_payload


if __name__ == "__main__":
    run_evaluation()
