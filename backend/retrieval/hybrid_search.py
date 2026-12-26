
from functools import lru_cache
from time import perf_counter

from backend.retrieval.dense_search import (
    get_dense_search_service,
)
from backend.retrieval.sparse_search import (
    get_sparse_search_service,
)
from backend.retrieval.schemas import SearchResult


class HybridSearchService:

    def __init__(
        self,
        dense_service=None,
        sparse_service=None,
        rrf_k=60,
    ):

        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")

        self.dense = (
            dense_service
            or get_dense_search_service()
        )

        self.sparse = (
            sparse_service
            or get_sparse_search_service()
        )

        self.rrf_k = rrf_k

    def fuse(
        self,
        dense_hits,
        sparse_hits,
        top_k=10,
    ):

        merged = {}

        for strategy, hits in (
            ("dense", dense_hits),
            ("sparse", sparse_hits),
        ):

            seen = set()

            for rank, hit in enumerate(
                hits, start=1
            ):

                chunk_id = hit.chunk_id

                if chunk_id in seen:
                    continue

                seen.add(chunk_id)

                if chunk_id not in merged:

                    merged[chunk_id] = hit.model_copy(
                        deep=True
                    )

                    merged[chunk_id].fusion_score = 0.0

                target = merged[chunk_id]

                target.fusion_score += (
                    1.0 / (self.rrf_k + rank)
                )

                if strategy == "dense":

                    target.dense_rank = rank
                    target.dense_score = hit.score

                else:

                    target.sparse_rank = rank
                    target.sparse_score = hit.score

        results = list(merged.values())

        for hit in results:
            hit.score = hit.fusion_score

        results.sort(
            key=lambda hit: (
                -hit.score,
                hit.chunk_id,
            )
        )

        return results[:top_k]

    def search(
        self,
        query,
        top_k=10,
        candidate_k=20,
        document_ids=None,
    ):

        started = perf_counter()

        if not 1 <= top_k <= candidate_k <= 100:
            raise ValueError(
                "Require 1 <= top_k <= candidate_k <= 100."
            )

        dense = self.dense.search(
            query,
            top_k=candidate_k,
            document_ids=document_ids,
        )

        sparse = self.sparse.search(
            query,
            top_k=candidate_k,
            document_ids=document_ids,
        )

        hits = self.fuse(
            dense.hits,
            sparse.hits,
            top_k=top_k,
        )

        return SearchResult(
            query=query,
            strategy="hybrid_rrf",
            hits=hits,
            dense_candidates=len(dense.hits),
            sparse_candidates=len(sparse.hits),
            elapsed_ms=round(
                (perf_counter() - started) * 1000,
                4,
            ),
        )


@lru_cache(maxsize=1)
def get_hybrid_search_service():

    return HybridSearchService()
