from fastapi import APIRouter
from app.core.config import get_settings

router = APIRouter(prefix="/api")
settings = get_settings()


@router.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}
