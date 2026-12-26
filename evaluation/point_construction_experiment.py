
import argparse
import json

from pathlib import Path
from time import perf_counter

import numpy as np

from backend.ingestion.pipeline import (
    DocumentIngestionPipeline,
)

from backend.indexing.point_builder import (
    PointBuilder,
)

from backend.indexing.exceptions import (
    IndexingInputError,
    VectorValidationError,
)

from backend.services.embedding_service import (
    get_embedding_service,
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
            "data/evaluation/"
            "point_construction.json"
        ),
    )

    args = parser.parse_args()

    print("POINT CONSTRUCTION EXPERIMENT")
    print("=" * 65)

    # Ingest PDF

    pipeline = DocumentIngestionPipeline()

    result = pipeline.ingest(args.pdf)

    chunks = result.chunks

    print("Document:", result.metadata.filename)
    print("Pages:", result.metadata.total_pages)
    print("Chunks:", len(chunks))

    # Generate real embeddings

    service = get_embedding_service()

    texts = [
        chunk.text
        for chunk in chunks
    ]

    start = perf_counter()

    vectors = service.embed_documents(texts)

    embedding_seconds = perf_counter() - start

    print("\nEMBEDDINGS")
    print("-" * 65)

    print("Shape:", vectors.shape)
    print("Dtype:", vectors.dtype)
    print("Bytes:", vectors.nbytes)
    print(
        "Generation seconds:",
        round(embedding_seconds, 6),
    )

    # Build points

    builder = PointBuilder(
        tokenizer=service.tokenizer,
    )

    start = perf_counter()

    points = builder.build_points(
        chunks,
        vectors,
    )

    construction_seconds = perf_counter() - start

    print("\nPOINT CONSTRUCTION")
    print("-" * 65)

    print("Points:", len(points))
    print(
        "Construction seconds:",
        round(construction_seconds, 6),
    )

    # Validate mapping

    checks = {
        "correct_point_count": (
            len(points) == len(chunks)
        ),
        "unique_point_ids": (
            len({point.id for point in points})
            == len(points)
        ),
        "point_ids_match_chunks": all(
            point.id == chunk.chunk_id
            for point, chunk in zip(
                points,
                chunks,
                strict=True,
            )
        ),
        "correct_vector_dimensions": all(
            len(point.vector) == service.dimensions
            for point in points
        ),
        "vector_order_preserved": all(
            np.array_equal(
                np.asarray(
                    point.vector,
                    dtype=np.float32,
                ),
                vectors[index],
            )
            for index, point in enumerate(points)
        ),
        "text_mapping_preserved": all(
            point.payload["text"] == chunk.text
            for point, chunk in zip(
                points,
                chunks,
                strict=True,
            )
        ),
        "document_identity_preserved": all(
            point.payload["document_id"]
            == result.metadata.document_id
            for point in points
        ),
        "page_metadata_preserved": all(
            point.payload["page_number"]
            == chunk.page_number
            for point, chunk in zip(
                points,
                chunks,
                strict=True,
            )
        ),
        "citation_metadata_preserved": all(
            point.payload["citation_label"]
            == chunk.citation_label
            for point, chunk in zip(
                points,
                chunks,
                strict=True,
            )
        ),
        "embedding_revision_preserved": all(
            point.payload["embedding_model_revision"]
            == service.model_revision
            for point in points
        ),
    }

    # Verify invalid matrix shape rejection

    try:
        builder.build_points(
            chunks,
            vectors[:-1],
        )

    except VectorValidationError:
        checks["row_count_mismatch_rejected"] = True

    else:
        checks["row_count_mismatch_rejected"] = False

    # Verify incorrect datatype rejection

    try:
        builder.build_points(
            chunks,
            vectors.astype(np.float64),
        )

    except VectorValidationError:
        checks["incorrect_dtype_rejected"] = True

    else:
        checks["incorrect_dtype_rejected"] = False

    # Verify duplicate chunk ID rejection

    try:
        builder.build_points(
            chunks + [chunks[0]],
            np.concatenate(
                [vectors, vectors[:1]],
                axis=0,
            ),
        )

    except IndexingInputError:
        checks["duplicate_chunk_id_rejected"] = True

    else:
        checks["duplicate_chunk_id_rejected"] = False

    # Verify non-finite vector rejection

    invalid_vectors = vectors.copy()

    invalid_vectors[0, 0] = np.nan

    try:
        builder.build_points(
            chunks,
            invalid_vectors,
        )

    except VectorValidationError:
        checks["non_finite_vector_rejected"] = True

    else:
        checks["non_finite_vector_rejected"] = False

    # Verify normalization rejection

    invalid_vectors = vectors.copy()

    invalid_vectors[0] *= 2

    try:
        builder.build_points(
            chunks,
            invalid_vectors,
        )

    except VectorValidationError:
        checks["invalid_norm_rejected"] = True

    else:
        checks["invalid_norm_rejected"] = False

    # Verify repeatability

    repeated_points = builder.build_points(
        chunks,
        vectors,
    )

    checks["deterministic_point_construction"] = all(
        first.model_dump(mode="json")
        == second.model_dump(mode="json")
        for first, second in zip(
            points,
            repeated_points,
            strict=True,
        )
    )

    # Display a sample point

    sample = points[0].model_dump(mode="json")

    sample["vector"] = sample["vector"][:10]

    print("\nSAMPLE POINT")
    print("-" * 65)

    print(
        json.dumps(
            sample,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "\nOnly the first 10 vector dimensions "
        "are displayed."
    )

    # Calculate serialized size

    serialized_bytes = sum(
        len(
            point.model_dump_json().encode("utf-8")
        )
        for point in points
    )

    print("\nSERIALIZATION")
    print("-" * 65)

    print("Raw vector bytes:", vectors.nbytes)

    print(
        "Serialized point bytes:",
        serialized_bytes,
    )

    # Validation results

    print("\nVALIDATION RESULTS")
    print("=" * 65)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:5} | {name}")

    passed_count = sum(checks.values())

    print(
        f"\nPassed: {passed_count}/{len(checks)}"
    )

    report = {
        "document": {
            "filename": result.metadata.filename,
            "document_id": result.metadata.document_id,
            "pages": result.metadata.total_pages,
            "chunks": len(chunks),
        },
        "embedding": {
            "shape": list(vectors.shape),
            "dtype": str(vectors.dtype),
            "raw_vector_bytes": vectors.nbytes,
            "generation_seconds": round(
                embedding_seconds,
                6,
            ),
        },
        "point_construction": {
            "point_count": len(points),
            "construction_seconds": round(
                construction_seconds,
                6,
            ),
            "serialized_point_bytes": serialized_bytes,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "database_modified": False,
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
