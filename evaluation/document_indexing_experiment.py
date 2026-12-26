
import argparse
import json

from pathlib import Path
from time import perf_counter

from backend.ingestion.pipeline import (
    DocumentIngestionPipeline,
)

from backend.indexing.indexing_service import (
    get_vector_indexing_service,
)

from backend.indexing.payload_indexes import (
    PayloadIndexManager,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pdf",
        required=True,
    )

    parser.add_argument(
        "--output",
        default=(
            "data/evaluation/document_indexing.json"
        ),
    )

    args = parser.parse_args()

    print("DOCUMENT INDEXING EXPERIMENT")
    print("=" * 65)

    service = get_vector_indexing_service()

    qdrant = service.qdrant_service

    if not qdrant.health_check():
        raise RuntimeError(
            "Qdrant is unavailable."
        )

    index_result = (
        PayloadIndexManager(
            qdrant_service=qdrant
        ).ensure_indexes()
    )

    before_count = qdrant.client.count(
        collection_name=service.collection_name,
        exact=True,
    ).count

    print("Collection:", service.collection_name)
    print("Points before indexing:", before_count)
    print("Indexing batch size:", service.batch_size)

    # Ingest PDF.

    start = perf_counter()

    document = (
        DocumentIngestionPipeline().ingest(args.pdf)
    )

    ingestion_seconds = perf_counter() - start

    print("\nDOCUMENT")
    print("-" * 65)

    print("Filename:", document.metadata.filename)

    print(
        "Document ID:",
        document.metadata.document_id,
    )

    print("Pages:", document.metadata.total_pages)

    print("Chunks:", len(document.chunks))

    print(
        "Ingestion seconds:",
        round(ingestion_seconds, 6),
    )

    document_count_before = (
        service.count_document_points(
            document.metadata.document_id
        )
    )

    print(
        "Existing document points:",
        document_count_before,
    )

    # Index the document.

    print("\nINDEXING DOCUMENT")
    print("-" * 65)

    result = service.index_document(document)

    print("Points written:", result.points_written)

    print(
        "Batches completed:",
        result.batches_completed,
    )

    print(
        "Verified points:",
        result.verified_points,
    )

    print(
        "Stored document points:",
        result.document_point_count,
    )

    print("\nPERFORMANCE")
    print("-" * 65)

    for key, value in (
        result.metrics.model_dump().items()
    ):

        print(f"{key}: {value}")

    # Inspect collection after indexing.

    after_count = qdrant.client.count(
        collection_name=service.collection_name,
        exact=True,
    ).count

    stats = qdrant.collection_stats()

    print("\nCOLLECTION STATISTICS")
    print("-" * 65)

    print("Status:", stats["status"])

    print("Points before:", before_count)

    print("Points after:", after_count)

    print(
        "Net point increase:",
        after_count - before_count,
    )

    print(
        "Indexed vectors:",
        stats["indexed_vectors_count"],
    )

    # Validate the resulting state.

    expected_count = len(document.chunks)

    checks = {
        "all_points_written": (
            result.points_written == expected_count
        ),
        "all_points_verified": (
            result.verified_points == expected_count
        ),
        "correct_document_point_count": (
            result.document_point_count
            == expected_count
        ),
        "correct_batch_count": (
            result.batches_completed
            == (
                expected_count
                +service.batch_size - 1
            ) // service.batch_size
        ),
        "unique_point_ids": (
            len(set(result.point_ids))
            == expected_count
        ),
        "correct_collection_growth": (
            after_count - before_count
            == expected_count - document_count_before
        ),
        "collection_compatible": (
            stats["compatible"] is True
        ),
        "payload_indexes_verified": (
            index_result["verified"] is True
        ),
    }

    print("\nVALIDATION RESULTS")
    print("=" * 65)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:5} | {name}")

    print(
        f"\nPassed: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    report = {
        "ingestion_seconds": round(
            ingestion_seconds,
            6,
        ),
        "indexing": result.model_dump(mode="json"),
        "collection_before": before_count,
        "collection_after": after_count,
        "document_points_before": (
            document_count_before
        ),
        "collection_statistics": stats,
        "payload_indexes": index_result,
        "checks": checks,
        "passed": all(checks.values()),
    }

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("Report saved to:", output)

    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
