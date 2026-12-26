
import logging

from fastapi import APIRouter, HTTPException

from backend.api.schemas import SearchRequest

from backend.retrieval.schemas import SearchResult

from backend.retrieval.dense_search import (
    get_dense_search_service,
)

from backend.retrieval.sparse_search import (
    get_sparse_search_service,
)

from backend.retrieval.hybrid_search import (
    get_hybrid_search_service,
)

from backend.retrieval.reranker import (
    get_reranking_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/search",
    tags=["Retrieval"],
)


@router.post("", response_model=SearchResult)
def search_documents(request: SearchRequest):

    factories = {
        "dense": get_dense_search_service,
        "bm25": get_sparse_search_service,
        "hybrid": get_hybrid_search_service,
        "reranked": get_reranking_service,
    }

    try:

        service = factories[request.strategy]()

        arguments = {
            "query": request.question,
            "top_k": request.top_k,
            "document_ids": request.document_ids,
        }

        if request.strategy in {
            "hybrid",
            "reranked",
        }:

            arguments["candidate_k"] = max(
                20,
                request.top_k,
            )

        return service.search(**arguments)

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except Exception as error:

        logger.exception("Retrieval failed")

        raise HTTPException(
            status_code=500,
            detail="Retrieval failed. Check backend logs.",
        ) from error
