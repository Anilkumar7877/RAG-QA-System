import os
import json
import urllib.request
import urllib.error
import urllib.parse
from typing import Dict, Any, Optional

IS_VERCEL = os.getenv("VERCEL") is not None
UPLOAD_DIR = "/tmp/data" if IS_VERCEL else os.getenv("UPLOAD_DIR", "../data")
os.makedirs(UPLOAD_DIR, exist_ok=True)

MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB


def get_supabase_config() -> Dict[str, Optional[str]]:
    """Retrieve Supabase URL and Key from environment variables."""
    url = (
        os.getenv("SUPABASE_URL")
        or os.getenv("NEXT_PUBLIC_SUPABASE_URL")
        or ""
    ).strip().rstrip("/")
    key = (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        or os.getenv("SUPABASE_KEY")
        or os.getenv("NEXT_PUBLIC_SUPABASE_ANON_KEY")
        or ""
    ).strip()
    bucket = (os.getenv("SUPABASE_STORAGE_BUCKET") or "pdfs").strip()
    return {"url": url, "key": key, "bucket": bucket}


def is_supabase_configured() -> bool:
    """Return True if both Supabase URL and Key are configured."""
    cfg = get_supabase_config()
    return bool(cfg["url"] and cfg["key"])


def ensure_supabase_bucket():
    """Verify or create the Supabase storage bucket if needed."""
    cfg = get_supabase_config()
    if not (cfg["url"] and cfg["key"]):
        return
    bucket = cfg["bucket"]
    req = urllib.request.Request(
        f"{cfg['url']}/storage/v1/bucket",
        data=json.dumps({"id": bucket, "name": bucket, "public": False}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {cfg['key']}",
            "apikey": cfg["key"],
            "Content-Type": "application/json"
        },
        method="POST"
    )
    try:
        with urllib.request.urlopen(req) as resp:
            pass
    except Exception:
        pass


def create_signed_upload_url(filename: str, session_id: str, file_size: int) -> Dict[str, Any]:
    """Create a signed upload URL for direct client-to-storage upload."""
    if file_size > MAX_FILE_SIZE_BYTES:
        raise ValueError("PDF too large. Max 200 pages / 25 MB.")

    clean_filename = os.path.basename(filename).replace(" ", "_")
    storage_path = f"{session_id}/{clean_filename}"

    cfg = get_supabase_config()
    if cfg["url"] and cfg["key"]:
        ensure_supabase_bucket()
        bucket = cfg["bucket"]
        sign_endpoint = f"{cfg['url']}/storage/v1/object/upload/sign/{bucket}/{storage_path}"
        req = urllib.request.Request(
            sign_endpoint,
            data=b"{}",
            headers={
                "Authorization": f"Bearer {cfg['key']}",
                "apikey": cfg["key"],
                "Content-Type": "application/json"
            },
            method="POST"
        )
        try:
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read().decode("utf-8"))
                relative_url = result.get("url", "")
                upload_url = f"{cfg['url']}/storage/v1{relative_url}"
                return {
                    "upload_url": upload_url,
                    "storage_type": "supabase",
                    "storage_path": storage_path,
                    "bucket": bucket,
                    "session_id": session_id,
                    "filename": clean_filename,
                    "method": "PUT"
                }
        except Exception as e:
            print(f"[Supabase Storage] Failed to generate signed upload URL: {e}")

    # Local / Vercel fallback
    local_path = os.path.join(UPLOAD_DIR, f"{session_id}_{clean_filename}")
    return {
        "upload_url": f"/api/upload-direct?session_id={session_id}&filename={clean_filename}",
        "storage_type": "local",
        "storage_path": local_path,
        "bucket": "local",
        "session_id": session_id,
        "filename": clean_filename,
        "method": "POST"
    }


def download_storage_file(storage_path: str, storage_type: str, local_dest: str) -> str:
    """Download or copy file from storage into local destination."""
    os.makedirs(os.path.dirname(os.path.abspath(local_dest)), exist_ok=True)
    if storage_type == "supabase":
        cfg = get_supabase_config()
        bucket = cfg["bucket"]
        encoded_path = urllib.parse.quote(storage_path, safe="/")
        download_url = f"{cfg['url']}/storage/v1/object/authenticated/{bucket}/{encoded_path}"
        req = urllib.request.Request(
            download_url,
            headers={
                "Authorization": f"Bearer {cfg['key']}",
                "apikey": cfg["key"]
            }
        )
        try:
            with urllib.request.urlopen(req) as resp:
                with open(local_dest, "wb") as out_f:
                    out_f.write(resp.read())
            return local_dest
        except Exception as e:
            public_url = f"{cfg['url']}/storage/v1/object/{bucket}/{encoded_path}"
            pub_req = urllib.request.Request(
                public_url,
                headers={"apikey": cfg["key"]}
            )
            with urllib.request.urlopen(pub_req) as resp:
                with open(local_dest, "wb") as out_f:
                    out_f.write(resp.read())
            return local_dest

    if os.path.exists(storage_path):
        if os.path.abspath(storage_path) != os.path.abspath(local_dest):
            import shutil
            shutil.copyfile(storage_path, local_dest)
        return local_dest
    raise FileNotFoundError(f"Storage file not found at: {storage_path}")


def find_session_pdf_in_supabase(session_id: str) -> Optional[str]:
    """Return the Supabase storage path for the first PDF stored under `session_id`, if any."""
    cfg = get_supabase_config()
    if not (cfg["url"] and cfg["key"]):
        print(f"[Supabase Storage] Not configured; cannot look up session {session_id}")
        return None
    bucket = cfg["bucket"]
    list_url = f"{cfg['url']}/storage/v1/object/list/{bucket}"
    clean_prefix = session_id.strip("/")
    payload = json.dumps({
        "prefix": clean_prefix,
        "limit": 10,
        "offset": 0,
        "sortBy": {"column": "name", "order": "asc"},
    }).encode("utf-8")
    req = urllib.request.Request(
        list_url,
        data=payload,
        headers={
            "Authorization": f"Bearer {cfg['key']}",
            "apikey": cfg["key"],
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            items = json.loads(resp.read().decode("utf-8"))
            print(f"[Supabase Storage] Listed {len(items)} items for prefix '{clean_prefix}'")
            for item in items:
                name = (item.get("name") or "").lstrip("/")
                if name and name.lower().endswith(".pdf"):
                    if name.startswith(f"{clean_prefix}/"):
                        return name
                    return f"{clean_prefix}/{name}"
    except Exception as e:
        print(f"[Supabase Storage] Failed listing objects for {session_id}: {e}")
    return None
