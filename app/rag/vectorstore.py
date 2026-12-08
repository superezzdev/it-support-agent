import hashlib
import logging
import threading
import time
from pathlib import Path
from pinecone import Pinecone, ServerlessSpec
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_lock = threading.Lock()
_embeddings = None
_vectorstore = None


EMBEDDING_DIMENSIONS = {
    "gemini-embedding-001": 3072,
    "gemini-embedding-2": 3072,
    "gemini-embedding-2-preview": 3072,
    "text-embedding-004": 768,
    "all-minilm-l6-v2": 384,
}


def get_embedding_dimension(model_name: str | None = None) -> int:
    if model_name is None and settings.embedding_dimension > 0:
        return settings.embedding_dimension

    name = (model_name or settings.embedding_model or "").strip()
    if not name:
        raise RuntimeError("Embedding model is not configured")

    normalized = name.lower().removeprefix("models/")
    if normalized in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[normalized]
    if "gemini-embedding-2" in normalized:
        return 3072
    if "gemini-embedding-001" in normalized:
        return 3072
    if "text-embedding-004" in normalized:
        return 768
    if "all-minilm" in normalized:
        return 384

    raise ValueError(
        f"Unsupported embedding model '{model_name or settings.embedding_model}' for Pinecone. "
        "Set EMBEDDING_DIMENSION or add the matching dimension to EMBEDDING_DIMENSIONS."
    )


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        with _lock:
            if _embeddings is None:
                if not settings.gemini_api_key:
                    raise RuntimeError("GEMINI_API_KEY is missing")
                kwargs = {
                    "model": settings.embedding_model,
                    "google_api_key": settings.gemini_api_key,
                }
                if settings.embedding_dimension > 0:
                    kwargs["output_dimensionality"] = settings.embedding_dimension
                _embeddings = GoogleGenerativeAIEmbeddings(**kwargs)
    return _embeddings


def ensure_index():
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing")

    desired_dimension = get_embedding_dimension()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    names = [x["name"] for x in pc.list_indexes()]

    if settings.pinecone_index_name in names:
        index_info = pc.describe_index(settings.pinecone_index_name)
        current_dimension = getattr(index_info, "dimension", None)
        if current_dimension is None and isinstance(index_info, dict):
            current_dimension = index_info.get("dimension")

        if current_dimension is not None and current_dimension != desired_dimension:
            raise RuntimeError(
                f"Pinecone index '{settings.pinecone_index_name}' has dimension {current_dimension}, "
                f"but embedding model '{settings.embedding_model}' requires {desired_dimension}. "
                "Refusing to delete existing index automatically."
            )
    else:
        logger.info(
            "Creating Pinecone index '%s' (dim=%s, cloud=%s, region=%s)",
            settings.pinecone_index_name,
            desired_dimension,
            settings.pinecone_cloud,
            settings.pinecone_region,
        )
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=desired_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )
        deadline = time.monotonic() + 120
        while not pc.describe_index(settings.pinecone_index_name).status["ready"]:
            if time.monotonic() > deadline:
                raise RuntimeError(f"Timed out waiting for Pinecone index '{settings.pinecone_index_name}'")
            time.sleep(1)

    return pc.Index(settings.pinecone_index_name)


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        with _lock:
            if _vectorstore is None:
                index = ensure_index()
                _vectorstore = PineconeVectorStore(
                    index=index,
                    embedding=get_embeddings(),
                    namespace=settings.pinecone_namespace,
                )
    return _vectorstore


def get_retriever():
    return get_vectorstore().as_retriever(search_kwargs={"k": settings.top_k})


def _source_basename(raw_source: object) -> str:
    return Path(str(raw_source or "unknown").replace("\\", "/")).name


def build_chunk_ids(chunks) -> list[str]:
    """Generate deterministic IDs so re-ingesting the same document upserts instead of duplicating."""
    ids: list[str] = []
    for idx, chunk in enumerate(chunks):
        source = _source_basename(chunk.metadata.get("source", "unknown"))
        payload = f"{source}:{idx}:{chunk.page_content}"
        ids.append(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32])
    return ids


def add_documents(chunks):
    chunk_list = list(chunks)
    if not chunk_list:
        return []
    store = get_vectorstore()
    ids = build_chunk_ids(chunk_list)
    return store.add_documents(chunk_list, ids=ids)
