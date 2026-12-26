
from functools import lru_cache
from time import perf_counter

from qdrant_client import models

from backend.services.embedding_service import (
    get_embedding_service,
)
from backend.services.qdrant_service import (
    get_qdrant_service,
)
from backend.registry.repository import (
    get_document_repository,
)
from backend.retrieval.schemas import (
    SearchHit,
    SearchResult,
)


def eligible_document_ids(repository, document_ids=None):

    documents = repository.list_documents(
        status="indexed",
        limit=1000,
    )

    eligible = {
        document.document_id
        for document in documents
    }

    if document_ids is not None:
        eligible.intersection_update(document_ids)

    return sorted(eligible)


def document_filter(document_ids):

    return models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchAny(
                    any=document_ids
                ),
            )
        ]
    )


class DenseSearchService:

    def __init__(
        self,
        embedding_service=None,
        qdrant_service=None,
        repository=None,
    ):

        self.embedding = (
            embedding_service
            or get_embedding_service()
        )

        self.qdrant = (
            qdrant_service
            or get_qdrant_service()
        )

        self.repository = (
            repository
            or get_document_repository()
        )

    def search(
        self,
        query,
        top_k=10,
        document_ids=None,
    ):

        started = perf_counter()

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100.")

        eligible = eligible_document_ids(
            self.repository,
            document_ids,
        )

        hits = []

        if eligible:

            self.qdrant.validate_collection()

            vector = self.embedding.embed_query(
                query.strip()
            )

            response = self.qdrant.client.query_points(
                collection_name=self.qdrant.collection_name,
                query=vector.tolist(),
                query_filter=document_filter(eligible),
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )

            for rank, point in enumerate(
                response.points, start=1
            ):

                hit = SearchHit.from_payload(
                    point.id,
                    point.payload,
                    point.score,
                )

                hit.dense_score = float(point.score)
                hit.dense_rank = rank

                hits.append(hit)

        return SearchResult(
            query=query,
            strategy="dense",
            hits=hits,
            dense_candidates=len(hits),
            elapsed_ms=round(
                (perf_counter() - started) * 1000,
                4,
            ),
        )


@lru_cache(maxsize=1)
def get_dense_search_service():

    return DenseSearchService()
