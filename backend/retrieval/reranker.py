
from functools import lru_cache
from threading import RLock
from time import perf_counter

import numpy as np
import torch

from sentence_transformers import CrossEncoder

from backend.retrieval.hybrid_search import (
    get_hybrid_search_service,
)
from backend.retrieval.schemas import SearchResult

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


class RerankingService:

    def __init__(self, hybrid_service=None, model=None):

        self.hybrid = (
            hybrid_service or get_hybrid_search_service()
        )

        self.model = model
        self.lock = RLock()

    def get_model(self):

        with self.lock:

            if self.model is None:

                torch.set_num_threads(4)

                self.model = CrossEncoder(
                    MODEL_NAME,
                    device="cpu",
                    max_length=512,
                    local_files_only=True,
                )

            return self.model

    def rerank(self, query, hits, top_k=5):

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("Invalid top_k.")

        if not hits:
            return []

        pairs = [
            (query, hit.text)
            for hit in hits
        ]

        with self.lock:

            model = self.get_model()

            with torch.inference_mode():

                scores = model.predict(
                    pairs,
                    batch_size=2,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )

        scores = np.asarray(scores).reshape(-1)

        if len(scores) != len(hits):
            raise RuntimeError(
                "Invalid reranking output shape."
            )

        if not np.isfinite(scores).all():
            raise RuntimeError(
                "Non-finite reranking scores."
            )

        results = []

        for hit, score in zip(hits, scores):

            item = hit.model_copy(deep=True)

            item.rerank_score = float(score)
            item.score = float(score)

            results.append(item)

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
        top_k=5,
        candidate_k=15,
        document_ids=None,
    ):

        started = perf_counter()

        if not 1 <= top_k <= candidate_k <= 100:
            raise ValueError(
                "Invalid retrieval limits."
            )

        hybrid = self.hybrid.search(
            query,
            top_k=candidate_k,
            candidate_k=max(20, candidate_k),
            document_ids=document_ids,
        )

        hits = self.rerank(
            query,
            hybrid.hits,
            top_k=top_k,
        )

        return SearchResult(
            query=query,
            strategy="hybrid_cross_encoder",
            hits=hits,
            dense_candidates=hybrid.dense_candidates,
            sparse_candidates=hybrid.sparse_candidates,
            elapsed_ms=round(
                (perf_counter() - started) * 1000,
                4,
            ),
        )


@lru_cache(maxsize=1)
def get_reranking_service():

    return RerankingService()
