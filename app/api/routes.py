import hmac
import logging
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from fastapi import APIRouter, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from app.core.config import get_settings, validate_runtime_settings
from app.rag.workflow import ask
from app.rag.vectorstore import add_documents
from app.services.ingestion import load_file, chunk_documents, SUPPORTED
from app.services.audit import write_audit

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")
settings = get_settings()

_UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_rate_lock = threading.Lock()
_rate_buckets: dict[str, deque[float]] = {}


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_rate_limit(request: Request) -> None:
    limit = settings.rate_limit_per_minute
    if limit <= 0:
        return
    now = time.monotonic()
    window = 60.0
    ip = _client_ip(request)
    with _rate_lock:
        bucket = _rate_buckets.setdefault(ip, deque())
        while bucket and now - bucket[0] > window:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again shortly.")
        bucket.append(now)


def _index_uploaded_file(path: Path, display_name: str) -> tuple[int, int]:
    docs = load_file(path)
    for doc in docs:
        doc.metadata["source"] = display_name
    chunks = chunk_documents(docs)
    if not chunks:
        raise ValueError("No readable text content found in the uploaded document.")
    ids = add_documents(chunks)
    return len(chunks), len(ids)


@router.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}


@router.get("/ready")
def ready():
    errors, warnings = validate_runtime_settings(settings)
    if errors:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "errors": errors, "warnings": warnings},
        )
    return {"status": "ready", "warnings": warnings}


@router.post("/chat")
def chat(payload: ChatRequest, request: Request):
    _check_rate_limit(request)
    try:
        result = ask(payload.question)
        write_audit(payload.question, result["source_used"], result.get("trace", []))

        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": result.get("trace", []),
            "citations": result.get("citations", []),
            "rewritten_query": result.get("current_query", payload.question),
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(
            status_code=500,
            detail="Unable to process your request right now. Please try again later.",
        ) from exc


@router.post("/ingest")
async def ingest(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    if not settings.admin_api_key or not hmac.compare_digest(x_admin_key, settings.admin_api_key):
        raise HTTPException(status_code=401, detail="Invalid admin key")

    raw_name = (file.filename or "").strip()
    safe_name = Path(raw_name).name
    if not safe_name:
        raise HTTPException(status_code=400, detail="Missing filename")

    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400, detail=f"Supported: {', '.join(sorted(SUPPORTED))}")

    max_bytes = settings.max_upload_bytes
    total_read = 0

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dest = Path(tmp_dir) / safe_name
            with dest.open("wb") as out:
                while True:
                    chunk = await file.read(_UPLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    total_read += len(chunk)
                    if total_read > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB",
                        )
                    out.write(chunk)

            if total_read == 0:
                raise HTTPException(status_code=400, detail="Uploaded file is empty")

            num_chunks, num_ids = await run_in_threadpool(_index_uploaded_file, dest, safe_name)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Document ingestion failed for %s", safe_name)
        raise HTTPException(
            status_code=500,
            detail="Document indexing failed. Please verify the file and server configuration.",
        ) from exc
    finally:
        await file.close()

    write_audit(f"[INGEST] {safe_name}", "admin_ingest", [f"Indexed {num_chunks} chunks -> {num_ids} vectors"])
    return {
        "message": "Document indexed",
        "file": safe_name,
        "chunks": num_chunks,
        "ids_created": num_ids,
    }
