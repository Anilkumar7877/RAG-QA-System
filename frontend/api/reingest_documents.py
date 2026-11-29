import os
import sys
import sqlite3
import hashlib
from pathlib import Path
from dotenv import load_dotenv

# Add frontend/api to path
API_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(API_DIR))

load_dotenv()
load_dotenv(API_DIR / ".env")
load_dotenv(API_DIR.parent / ".env")
load_dotenv(API_DIR.parent.parent / "backend" / ".env")

import ingest
import chromadb
from embeddings import get_embeddings_model, get_embedding_provider, get_embedding_model_name

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CHROMA_PATH = Path(ingest.CHROMA_PATH).resolve()


def clean_incompatible_cache():
    """Wipe old 768-dim Gemini entries from the SQLite cache."""
    cache_path = ingest.get_cache_db_path()
    if os.path.exists(cache_path):
        print(f"Cleaning incompatible cache entries in {cache_path}...")
        conn = sqlite3.connect(cache_path)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(chunk_embeddings)")
        cols = [c[1] for c in cur.fetchall()]
        if cols:
            cur.execute("DELETE FROM chunk_embeddings WHERE length(embedding) > 5000")
            conn.commit()
            print("  Incompatible Gemini cache entries cleared.")
        conn.close()


def reingest_all_documents():
    clean_incompatible_cache()

    provider = get_embedding_provider()
    model_name = get_embedding_model_name(provider)
    print(f"\nRe-ingesting documents using {provider} ({model_name})...")
    print(f"Data directory: {DATA_DIR}")
    print(f"Chroma directory: {CHROMA_PATH}\n")

    if not DATA_DIR.exists():
        print(f"Data directory does not exist: {DATA_DIR}")
        return

    # Known session mappings matching cached mindmaps/summaries
    session_mapping = {
        "automotive_comprehensive_guide.pdf": "session_50865e0a37b7",
        "Anil_Kumar_Resume (1).pdf": "session_2b060d2416aa",
    }

    pdf_files = sorted(list(DATA_DIR.glob("*.pdf")))
    print(f"Found {len(pdf_files)} PDF files in data directory.\n")

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    for pdf_path in pdf_files:
        filename = pdf_path.name
        if filename in session_mapping:
            session_id = session_mapping[filename]
        else:
            clean_name = filename.replace(' ', '_').replace('.', '_')
            if len(f"session_{clean_name}") > 60:
                short_hash = hashlib.md5(filename.encode()).hexdigest()[:10]
                session_id = f"session_{clean_name[:40]}_{short_hash}"
            else:
                session_id = f"session_{clean_name}"
        print(f"--- Processing: {filename} (session: {session_id}) ---")

        # Delete any existing old collection to ensure clean vectors
        try:
            client.delete_collection(session_id)
            print(f"  Deleted old collection '{session_id}'")
        except Exception:
            pass

        try:
            chunks = ingest.ingest_pdf(str(pdf_path), session_id)
            print(f"  Successfully re-ingested {filename} ({chunks} chunks)\n")
        except ValueError as e:
            print(f"  Skipped/Rejected {filename}: {e}\n")
        except Exception as e:
            print(f"  Error re-ingesting {filename}: {e}\n")


if __name__ == "__main__":
    reingest_all_documents()
