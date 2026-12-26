
import logging

from fastapi import APIRouter, HTTPException

from backend.document_service import (
    get_document_service,
)

from backend.services.qdrant_service import (
    get_qdrant_service,
)

from backend.services.ollama_service import (
    get_ollama_service,
)

from backend.core.config import settings

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/stats",
    tags=["System"],
)


@router.get("")
def system_statistics():

    try:

        repository = (
            get_document_service().repository
        )

        qdrant = get_qdrant_service()
        ollama = get_ollama_service()

        qdrant_ready = qdrant.health_check()
        ollama_ready = ollama.health_check()

        collection = None

        if (
            qdrant_ready
            and qdrant.collection_exists()
        ):

            collection = qdrant.collection_stats()

        return {
            "application": "ScholarRAG",
            "total_documents": (
                repository.count_documents()
            ),
            "indexed_documents": (
                repository.count_documents(
                    status="indexed"
                )
            ),
            "pending_documents": (
                repository.count_documents(
                    status="pending"
                )
            ),
            "indexing_documents": (
                repository.count_documents(
                    status="indexing"
                )
            ),
            "failed_documents": (
                repository.count_documents(
                    status="failed"
                )
            ),
            "total_chunks": (
                collection["points_count"]
                if collection else 0
            ),
            "embedding_dimensions": (
                settings.embedding_dimensions
            ),
            "embedding_model": (
                settings.embedding_model_name
            ),
            "generation_model": (
                settings.ollama_model
            ),
            "reranking_model": (
                "cross-encoder/ms-marco-MiniLM-L6-v2"
            ),
            "qdrant_ready": qdrant_ready,
            "ollama_ready": ollama_ready,
            "local_inference": True,
        }

    except Exception as error:

        logger.exception("Statistics unavailable")

        raise HTTPException(
            status_code=503,
            detail="System statistics are unavailable.",
        ) from error
