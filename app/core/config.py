from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]
INSECURE_ADMIN_KEYS = {"", "change-me", "change-me-in-production"}


class Settings(BaseSettings):
    app_name: str = "Enterprise IT Support Agentic RAG Copilot"
    app_env: str = "development"
    gemini_api_key: str = ""
    tavily_api_key: str = ""
    pinecone_api_key: str = ""
    pinecone_index_name: str = "fde-it-support-rag"
    pinecone_namespace: str = "company-it-kb"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 0  # 0 uses the model's default dimension
    gemini_model: str = "gemini-3.5-flash-lite"
    top_k: int = 4
    max_retries: int = 1
    max_upload_mb: int = 10
    request_timeout_seconds: float = 30.0
    rate_limit_per_minute: int = 30
    admin_api_key: str = "change-me"
    audit_db_path: str = str(BASE_DIR / "data" / "audit.db")
    upload_dir: str = str(BASE_DIR / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")

    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() == "production"

    @property
    def max_upload_bytes(self) -> int:
        return max(1, self.max_upload_mb) * 1024 * 1024


def validate_runtime_settings(settings: Settings) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for runtime configuration checks."""
    errors: list[str] = []
    warnings: list[str] = []

    if not settings.gemini_api_key.strip():
        errors.append("GEMINI_API_KEY is missing")
    if not settings.pinecone_api_key.strip():
        errors.append("PINECONE_API_KEY is missing")
    if settings.admin_api_key.strip() in INSECURE_ADMIN_KEYS:
        msg = "ADMIN_API_KEY must be set to a strong secret value"
        if settings.is_production:
            errors.append(msg)
        else:
            warnings.append(msg)
    if not settings.tavily_api_key.strip():
        warnings.append("TAVILY_API_KEY is missing; web search fallback will be skipped")

    return errors, warnings


@lru_cache
def get_settings() -> Settings:
    return Settings()
