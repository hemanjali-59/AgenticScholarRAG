
import json
import math

from pathlib import Path
from statistics import mean

from backend.retrieval.hybrid_search import (
    get_hybrid_search_service,
)

from backend.retrieval.reranker import (
    get_reranking_service,
)

# Provisional page-level relevance judgments
# for the existing sample research paper.
# Review these against the original PDF before
# treating the results as final evaluation metrics.

DATASET = [
    {
        "query": (
            "What are the major components "
            "of the proposed system?"
        ),
        "relevant_pages": [3],
    },
    {
        "query": (
            "How are nutrient-level recommendations generated?"
        ),
        "relevant_pages": [4],
    },
    {
        "query": (
            "What is the motivation behind the research?"
        ),
        "relevant_pages": [1],
    },
    {
        "query": (
            "What future work is proposed?"
        ),
        "relevant_pages": [6],
    },
    {
        "query": (
            "What model hyperparameters were used?"
        ),
        "relevant_pages": [4],
    },
    {
        "query": (
            "What does the literature survey discuss?"
        ),
        "relevant_pages": [2],
    },
]


def calculate_metrics(pages, relevant_pages):

    relevant = set(relevant_pages)

    # Deduplicate pages while preserving retrieval order.
    pages = list(dict.fromkeys(pages))

    found = set(pages).intersection(relevant)

    recall = len(found) / len(relevant)

    reciprocal_rank = 0.0

    for rank, page in enumerate(pages, start=1):

        if page in relevant:

            reciprocal_rank = 1.0 / rank
            break

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, page in enumerate(pages, start=1)
        if page in relevant
    )

    ideal = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(
            1,
            min(len(relevant), 5) + 1,
        )
    )

    return {
        "recall_at_5": recall,
        "mrr_at_5": reciprocal_rank,
        "ndcg_at_5": dcg / ideal if ideal else 0.0,
    }


def main():

    hybrid = get_hybrid_search_service()
    reranker = get_reranking_service()

    document_ids = [
        "b94dbeb77626c8cfc5342294425af2c26b65dfe5173935f733395b4762b5bebd"
    ]

    # Warm up both models before measuring.
    reranker.search(
        "What is the proposed method?",
        document_ids=document_ids,
    )

    strategies = {
        "dense": hybrid.dense,
        "bm25": hybrid.sparse,
        "hybrid_rrf": hybrid,
        "cross_encoder": reranker,
    }

    report = {}

    for name, service in strategies.items():

        records = []

        for item in DATASET:

            result = service.search(
                item["query"],
                top_k=5,
                document_ids=document_ids,
            )

            pages = [
                hit.page_number
                for hit in result.hits
            ]

            metrics = calculate_metrics(
                pages,
                item["relevant_pages"],
            )

            records.append({
                "query": item["query"],
                "retrieved_pages": pages,
                "relevant_pages": item["relevant_pages"],
                "elapsed_ms": result.elapsed_ms,
                **metrics,
            })

        summary = {
            key: round(
                mean(record[key] for record in records),
                4,
            )
            for key in [
                "recall_at_5",
                "mrr_at_5",
                "ndcg_at_5",
                "elapsed_ms",
            ]
        }

        report[name] = {
            "summary": summary,
            "queries": records,
        }

        print(name, json.dumps(summary))

    output = Path(
        "data/evaluation/retrieval_benchmark.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("Report saved:", output)


if __name__ == "__main__":
    main()
