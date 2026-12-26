
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse

from backend.core.config import settings
from backend.services.qdrant_service import get_qdrant_service
from backend.services.ollama_service import get_ollama_service

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Local-first agentic research assistant API",
)


@app.get("/", tags=["Application"])
def root() -> dict:
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "status": "running",
        "documentation": "/docs",
    }


@app.get("/health/live", tags=["Health"])
def liveness() -> dict:
    return {
        "status": "alive",
    }


@app.get("/health/ready", tags=["Health"])
def readiness() -> JSONResponse:
    qdrant = get_qdrant_service()
    ollama = get_ollama_service()

    qdrant_healthy = qdrant.health_check()
    ollama_healthy = ollama.health_check()

    default_model_available = False

    if ollama_healthy:
        try:
            default_model_available = ollama.model_exists()
        except Exception:
            default_model_available = False

    is_ready = all(
        [
            qdrant_healthy,
            ollama_healthy,
            default_model_available,
        ]
    )

    return JSONResponse(
        status_code=(
            status.HTTP_200_OK
            if is_ready
            else status.HTTP_503_SERVICE_UNAVAILABLE
        ),
        content={
            "status": "ready" if is_ready else "not_ready",
            "services": {
                "qdrant": qdrant_healthy,
                "ollama": ollama_healthy,
                "default_model_available": default_model_available,
            },
            "default_model": settings.ollama_model,
        },
    )


@app.get("/api/v1/models", tags=["Models"])
def list_models() -> dict:
    ollama = get_ollama_service()

    try:
        models = ollama.list_models()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ollama is unavailable",
        ) from exc

    return {
        "default_model": settings.ollama_model,
        "available_models": models,
        "total_models": len(models),
    }


from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes.documents import (
    router as documents_router,
)

from backend.api.routes.search import (
    router as search_router,
)

from backend.api.routes.chat import (
    router as chat_router,
)

from backend.api.routes.stats import (
    router as stats_router,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(documents_router)
app.include_router(search_router)
app.include_router(chat_router)
app.include_router(stats_router)
