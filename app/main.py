import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from app.api.routes import router
from app.core.config import BASE_DIR, get_settings, validate_runtime_settings
from app.core.logging import configure_logging
from app.services.audit import init_db

configure_logging()
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    errors, warnings = validate_runtime_settings(settings)
    for warning in warnings:
        logger.warning("Configuration warning: %s", warning)
    if errors:
        if settings.is_production:
            raise RuntimeError("Invalid production configuration: " + "; ".join(errors))
        for error in errors:
            logger.warning("Configuration error (non-production): %s", error)
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)

app.include_router(router)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"app_name": settings.app_name})
