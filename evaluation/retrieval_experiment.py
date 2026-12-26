
from time import perf_counter

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from backend.core.config import settings

QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

DOCUMENTS = [
    {
        "id": "doc_1",
        "topic": "Semantic Search",
        "text": (
            "Semantic search retrieves documents based on "
            "the meaning of a query using dense vector "
            "representations and similarity measurements."
        ),
    },
    {
        "id": "doc_2",
        "topic": "Vector Databases",
        "text": (
            "Vector databases store high-dimensional embeddings "
            "and support efficient nearest-neighbor search "
            "using specialized indexes."
        ),
    },
    {
        "id": "doc_3",
        "topic": "Retrieval-Augmented Generation",
        "text": (
            "Retrieval-augmented generation retrieves relevant "
            "external knowledge and provides it to a language "
            "model as context for generating grounded answers."
        ),
    },
    {
        "id": "doc_4",
        "topic": "Transformer Architecture",
        "text": (
            "Transformers use multi-head self-attention to model "
            "relationships between tokens and produce "
            "contextual representations."
        ),
    },
    {
        "id": "doc_5",
        "topic": "Nutrition",
        "text": (
            "A balanced diet includes vegetables, fruits, "
            "proteins, whole grains, and essential nutrients."
        ),
    },
    {
        "id": "doc_6",
        "topic": "Cooking",
        "text": (
            "Pasta is prepared by boiling it in salted water "
            "until it reaches the desired texture."
        ),
    },
    {
        "id": "doc_7",
        "topic": "PDF Processing",
        "text": (
            "PDF document ingestion extracts text, detects "
            "sections, cleans formatting, and divides "
            "documents into searchable chunks."
        ),
    },
    {
        "id": "doc_8",
        "topic": "Model Evaluation",
        "text": (
            "Information retrieval systems are evaluated "
            "using Recall at K, Mean Reciprocal Rank, "
            "and normalized discounted cumulative gain."
        ),
    },
]

QUERIES = [
    ("How can I search by meaning instead of keywords?", "doc_1"),
    ("Where should I store embedding vectors?", "doc_2"),
    ("How can an LLM answer using external documents?", "doc_3"),
    ("How does self-attention represent tokens?", "doc_4"),
    ("What foods are part of a healthy diet?", "doc_5"),
    ("How do I prepare pasta?", "doc_6"),
    ("How can I extract and split research PDFs?", "doc_7"),
    ("Which metrics measure retrieval performance?", "doc_8"),
]


def evaluate(
    model,
    document_embeddings,
    use_instruction: bool,
    top_k: int=3,
) -> dict:
    hits_at_1 = 0
    hits_at_k = 0
    reciprocal_ranks = []
    latencies = []

    print("\n" + "=" * 70)
    print("Query instruction enabled:", use_instruction)
    print("=" * 70)

    for query, expected_id in QUERIES:
        query_text = (
            QUERY_INSTRUCTION + query
            if use_instruction
            else query
        )

        start = perf_counter()

        query_embedding = model.encode(
            [query_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]

        scores = document_embeddings @ query_embedding

        ranked_indices = np.argsort(
            -scores,
            kind="stable",
        )

        elapsed = perf_counter() - start
        latencies.append(elapsed)

        ranked_ids = [
            DOCUMENTS[int(index)]["id"]
            for index in ranked_indices
        ]

        rank = ranked_ids.index(expected_id) + 1

        hits_at_1 += int(rank == 1)
        hits_at_k += int(rank <= top_k)
        reciprocal_ranks.append(1.0 / rank)

        print(f"\nQuery: {query}")
        print("Expected document:", expected_id)
        print("Expected document rank:", rank)

        for position, index in enumerate(
            ranked_indices[:top_k],
            start=1,
        ):
            document = DOCUMENTS[int(index)]

            print(
                f"  {position}. {document['id']} | "
                f"{document['topic']} | "
                f"score={scores[index]:.6f}"
            )

    total = len(QUERIES)

    return {
        "recall_at_1": hits_at_1 / total,
        f"recall_at_{top_k}": hits_at_k / total,
        "mrr": float(np.mean(reciprocal_ranks)),
        "mean_latency_ms": float(np.mean(latencies) * 1000),
        "median_latency_ms": float(np.median(latencies) * 1000),
    }


def main() -> None:
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)

    model = SentenceTransformer(
        settings.embedding_model_name,
        revision=settings.embedding_model_revision,
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
    )

    model.eval()

    texts = [document["text"] for document in DOCUMENTS]

    with torch.inference_mode():
        document_embeddings = model.encode(
            texts,
            batch_size=4,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        print("Documents:", len(DOCUMENTS))
        print("Queries:", len(QUERIES))
        print("Document embeddings:", document_embeddings.shape)

        # Warm-up before measuring query latency.
        model.encode(
            ["Semantic search warm-up."],
            show_progress_bar=False,
        )

        baseline = evaluate(
            model,
            document_embeddings,
            use_instruction=False,
        )

        instructed = evaluate(
            model,
            document_embeddings,
            use_instruction=True,
        )

    print("\nFINAL COMPARISON")
    print("-" * 70)

    print(
        f"{'Metric':<25}"
        f"{'Without instruction':>22}"
        f"{'With instruction':>22}"
    )

    for metric in baseline:
        print(
            f"{metric:<25}"
            f"{baseline[metric]:>22.4f}"
            f"{instructed[metric]:>22.4f}"
        )


if __name__ == "__main__":
    main()
