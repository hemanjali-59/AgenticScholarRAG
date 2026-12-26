
import re

from functools import lru_cache
from time import perf_counter

from rank_bm25 import BM25Okapi

from backend.services.qdrant_service import (
    get_qdrant_service,
)
from backend.registry.repository import (
    get_document_repository,
)
from backend.retrieval.dense_search import (
    eligible_document_ids,
    document_filter,
)
from backend.retrieval.schemas import (
    SearchHit,
    SearchResult,
)

TOKEN_PATTERN = re.compile(r"\b\w+\b")


def tokenize(text):

    return TOKEN_PATTERN.findall(
        text.casefold()
    )


class SparseSearchService:

    def __init__(
        self,
        qdrant_service=None,
        repository=None,
    ):

        self.qdrant = (
            qdrant_service
            or get_qdrant_service()
        )

        self.repository = (
            repository
            or get_document_repository()
        )

    def load_corpus(self, document_ids):

        if not document_ids:
            return []

        self.qdrant.validate_collection()

        points = []
        offset = None

        while True:

            records, next_offset = (
                self.qdrant.client.scroll(
                    collection_name=(
                        self.qdrant.collection_name
                    ),
                    scroll_filter=document_filter(
                        document_ids
                    ),
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            )

            points.extend(records)

            if len(points) > 20000:
                raise RuntimeError(
                    "Local BM25 corpus limit exceeded."
                )

            if next_offset is None:
                break

            offset = next_offset

        return points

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
            raise ValueError("Invalid top_k.")

        eligible = eligible_document_ids(
            self.repository,
            document_ids,
        )

        points = self.load_corpus(eligible)

        query_tokens = tokenize(query)

        hits = []

        if points and query_tokens:

            corpus = [
                tokenize(point.payload["text"])
                for point in points
            ]

            if any(corpus):

                bm25 = BM25Okapi(corpus)

                scores = bm25.get_scores(
                    query_tokens
                )

                query_terms = set(query_tokens)

                candidates = [
                    index
                    for index, tokens in enumerate(corpus)
                    if query_terms.intersection(tokens)
                ]

                candidates.sort(
                    key=lambda index: (
                        -float(scores[index]),
                        str(points[index].id),
                    )
                )

                for rank, index in enumerate(
                    candidates[:top_k],
                    start=1,
                ):

                    point = points[index]

                    hit = SearchHit.from_payload(
                        point.id,
                        point.payload,
                        scores[index],
                    )

                    hit.sparse_score = float(scores[index])
                    hit.sparse_rank = rank

                    hits.append(hit)

        return SearchResult(
            query=query,
            strategy="bm25",
            hits=hits,
            sparse_candidates=len(hits),
            elapsed_ms=round(
                (perf_counter() - started) * 1000,
                4,
            ),
        )


@lru_cache(maxsize=1)
def get_sparse_search_service():

    return SparseSearchService()
