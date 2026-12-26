
import argparse
import json

from pathlib import Path
from time import perf_counter

import numpy as np

from backend.ingestion.pipeline import (
    DocumentIngestionPipeline,
)

from backend.services.embedding_service import (
    EmbeddingService,
)

from backend.services.embedding_exceptions import (
    EmbeddingTokenLimitError,
)


def run_validation(pdf_path, output_path):
    print("EMBEDDING VALIDATION")
    print("=" * 70)

    pipeline = DocumentIngestionPipeline()

    ingestion = pipeline.ingest(pdf_path)

    texts = [
        chunk.text
        for chunk in ingestion.chunks
    ]

    service = EmbeddingService()

    dimensions = service.dimensions

    print("Document:", ingestion.metadata.filename)
    print("Chunks:", len(texts))
    print("Dimensions:", dimensions)
    print("Batch size:", service.batch_size)

    # -------------------------------------------------
    # Warmup
    # -------------------------------------------------

    start = perf_counter()

    service.warmup()

    warmup_seconds = perf_counter() - start

    # -------------------------------------------------
    # Actual document embeddings
    # -------------------------------------------------

    start = perf_counter()

    embeddings = service.embed_documents(texts)

    embedding_seconds = perf_counter() - start

    print("\nEMBEDDING MATRIX")
    print("-" * 70)

    print("Shape:", embeddings.shape)
    print("Dtype:", embeddings.dtype)
    print("Bytes:", embeddings.nbytes)
    print("Generation seconds:", embedding_seconds)

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    print("Minimum norm:", float(norms.min()))
    print("Maximum norm:", float(norms.max()))

    # -------------------------------------------------
    # Repeatability
    # -------------------------------------------------

    repeated = service.embed_documents(texts)

    repeat_difference = float(
        np.max(
            np.abs(embeddings - repeated)
        )
    )

    repeat_similarities = np.sum(
        embeddings * repeated,
        axis=1,
    )

    print("\nREPEATABILITY")
    print("-" * 70)

    print(
        "Maximum absolute difference:",
        repeat_difference,
    )

    print(
        "Minimum corresponding cosine similarity:",
        float(repeat_similarities.min()),
    )

    # -------------------------------------------------
    # Pairwise cosine similarity
    # -------------------------------------------------

    similarity_matrix = (
        embeddings @ embeddings.T
    )

    diagonal = np.diag(similarity_matrix)

    off_diagonal_mask = ~np.eye(
        len(texts),
        dtype=bool,
    )

    off_diagonal = similarity_matrix[
        off_diagonal_mask
    ]

    symmetric = bool(
        np.allclose(
            similarity_matrix,
            similarity_matrix.T,
            atol=1e-6,
            rtol=0,
        )
    )

    print("\nCOSINE SIMILARITY MATRIX")
    print("-" * 70)

    print("Shape:", similarity_matrix.shape)
    print("Symmetric:", symmetric)

    print(
        "Minimum similarity:",
        float(similarity_matrix.min()),
    )

    print(
        "Maximum similarity:",
        float(similarity_matrix.max()),
    )

    # -------------------------------------------------
    # Duplicate input consistency
    # -------------------------------------------------

    duplicates = service.embed_documents(
        [texts[0], texts[0]]
    )

    duplicate_similarity = float(
        duplicates[0] @ duplicates[1]
    )

    # -------------------------------------------------
    # Actual tokenizer boundary verification
    # -------------------------------------------------

    content_limit = (
        service.tokenizer.available_content_tokens
    )

    boundary_text = (
        "machine " * content_limit
    ).strip()

    boundary_count = (
        service.tokenizer.count_tokens(
            boundary_text,
            add_special_tokens=True,
        )
    )

    boundary_vector = (
        service.embed_documents(
            [boundary_text]
        )
    )

    overflow_text = (
        boundary_text + " machine"
    )

    overflow_rejected = False

    try:
        service.embed_documents(
            [overflow_text]
        )

    except EmbeddingTokenLimitError:
        overflow_rejected = True

    # -------------------------------------------------
    # Query instruction boundary verification
    # -------------------------------------------------

    query_boundary_rejected = False

    if service.use_query_instruction:
        try:
            service.embed_query(
                boundary_text
            )

        except EmbeddingTokenLimitError:
            query_boundary_rejected = True

    else:
        query_boundary_rejected = None

    # -------------------------------------------------
    # Query embedding validation
    # -------------------------------------------------

    query = (
        "How does transfer learning support "
        "personalized dietary recommendations?"
    )

    start = perf_counter()

    query_vector = service.embed_query(query)

    query_seconds = perf_counter() - start

    scores = embeddings @ query_vector

    ranked_indices = np.argsort(
        -scores,
        kind="stable",
    )

    top_results = []

    print("\nQUERY RETRIEVAL SMOKE TEST")
    print("-" * 70)

    print("Query:", query)

    for rank, index in enumerate(
        ranked_indices[:5],
        start=1,
    ):
        chunk = ingestion.chunks[int(index)]

        item = {
            "rank": rank,
            "chunk_id": chunk.chunk_id,
            "page_number": chunk.page_number,
            "section": chunk.section_title,
            "score": float(scores[index]),
            "preview": chunk.text[:250],
        }

        top_results.append(item)

        print(
            f"\nRank {rank} | "
            f"Page {chunk.page_number} | "
            f"Score {scores[index]:.6f}"
        )

        print("Section:", chunk.section_title)
        print("Preview:", chunk.text[:250])

    # -------------------------------------------------
    # Integrity checks
    # -------------------------------------------------

    checks = {
        "correct_matrix_shape": (
            embeddings.shape
            == (len(texts), dimensions)
        ),
        "correct_dtype": (
            embeddings.dtype == np.float32
        ),
        "finite_embeddings": bool(
            np.isfinite(embeddings).all()
        ),
        "unit_normalization": bool(
            np.allclose(
                norms,
                1.0,
                atol=1e-5,
                rtol=0,
            )
        ),
        "repeatable_embeddings": (
            repeat_difference <= 1e-5
        ),
        "repeatable_cosine_similarity": bool(
            np.allclose(
                repeat_similarities,
                1.0,
                atol=1e-5,
                rtol=0,
            )
        ),
        "symmetric_similarity_matrix": (
            symmetric
        ),
        "unit_similarity_diagonal": bool(
            np.allclose(
                diagonal,
                1.0,
                atol=1e-5,
                rtol=0,
            )
        ),
        "valid_cosine_range": bool(
            (
                similarity_matrix >= -1.00001
            ).all()
            and (
                similarity_matrix <= 1.00001
            ).all()
        ),
        "duplicate_input_consistency": (
            abs(duplicate_similarity - 1.0)
            <= 1e-5
        ),
        "exact_token_boundary": (
            boundary_count
            == service.max_tokens
            and boundary_vector.shape
            == (1, dimensions)
        ),
        "token_overflow_rejected": (
            overflow_rejected
        ),
        "correct_query_shape": (
            query_vector.shape == (dimensions,)
        ),
        "correct_query_dtype": (
            query_vector.dtype == np.float32
        ),
        "finite_query_vector": bool(
            np.isfinite(query_vector).all()
        ),
        "normalized_query_vector": bool(
            np.isclose(
                np.linalg.norm(query_vector),
                1.0,
                atol=1e-5,
                rtol=0,
            )
        ),
    }

    if service.use_query_instruction:
        checks[
            "query_instruction_overflow_rejected"
        ] = query_boundary_rejected

    passed = all(checks.values())

    report = {
        "model": service.model_info(),
        "document": {
            "filename": ingestion.metadata.filename,
            "document_id": (
                ingestion.metadata.document_id
            ),
            "pages": ingestion.metadata.total_pages,
            "chunks": len(texts),
        },
        "embedding_matrix": {
            "shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
            "bytes": embeddings.nbytes,
            "minimum_norm": float(norms.min()),
            "maximum_norm": float(norms.max()),
            "mean_norm": float(norms.mean()),
        },
        "performance": {
            "warmup_seconds": warmup_seconds,
            "embedding_seconds": embedding_seconds,
            "documents_per_second": (
                len(texts) / embedding_seconds
            ),
            "query_latency_ms": (
                query_seconds * 1000
            ),
        },
        "repeatability": {
            "maximum_absolute_difference": (
                repeat_difference
            ),
            "minimum_cosine_similarity": float(
                repeat_similarities.min()
            ),
            "duplicate_similarity": (
                duplicate_similarity
            ),
        },
        "similarity_statistics": {
            "minimum": float(
                similarity_matrix.min()
            ),
            "maximum": float(
                similarity_matrix.max()
            ),
            "off_diagonal_mean": (
                float(off_diagonal.mean())
                if off_diagonal.size
                else None
            ),
            "off_diagonal_std": (
                float(off_diagonal.std())
                if off_diagonal.size
                else None
            ),
        },
        "token_boundary": {
            "maximum_tokens": service.max_tokens,
            "tested_tokens": boundary_count,
            "overflow_rejected": overflow_rejected,
            "query_instruction_overflow_rejected": (
                query_boundary_rejected
            ),
        },
        "retrieval_smoke_test": {
            "query": query,
            "results": top_results,
        },
        "checks": checks,
        "passed": passed,
    }

    print("\nVALIDATION RESULTS")
    print("=" * 70)

    for name, result in checks.items():
        status = "PASS" if result else "FAIL"

        print(f"{status:5} | {name}")

    print(
        f"\nPassed: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    output = Path(output_path)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("Report saved to:", output)

    return passed


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pdf",
        required=True,
    )

    parser.add_argument(
        "--output",
        default=(
            "data/evaluation/"
            "embedding_validation.json"
        ),
    )

    args = parser.parse_args()

    passed = run_validation(
        args.pdf,
        args.output,
    )

    raise SystemExit(
        0 if passed else 1
    )


if __name__ == "__main__":
    main()
