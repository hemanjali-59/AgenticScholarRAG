
import argparse
import json

from dataclasses import replace
from pathlib import Path
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

from backend.ingestion.pipeline import (
    DocumentIngestionPipeline,
)

from backend.indexing.point_builder import (
    PointBuilder,
)

from backend.registry.configuration import (
    sha256_json,
)

from backend.registry.models import (
    DocumentManifest,
    ChunkManifestEntry,
)

from backend.registry.storage_inspector import (
    get_qdrant_storage_inspector,
)

from backend.registry.manifest_verifier import (
    ManifestVerifier,
)


def build_manifest(pdf):

    ingestion = (
        DocumentIngestionPipeline().ingest(pdf)
    )

    builder = PointBuilder()

    entries = []

    for chunk in ingestion.chunks:

        payload = builder.build_payload(chunk)

        if hasattr(payload, "model_dump"):

            payload = payload.model_dump(
                mode="json"
            )

        entries.append(
            ChunkManifestEntry(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                payload_sha256=sha256_json(
                    payload
                ),
            )
        )

    return DocumentManifest(
        document_id=(
            ingestion.metadata.document_id
        ),
        total_pages=(
            ingestion.metadata.total_pages
        ),
        entries=tuple(entries),
    )


def run_experiment(pdf):

    started = perf_counter()

    manifest = build_manifest(pdf)

    manifest_build_ms = (
        perf_counter() - started
    ) * 1000

    inspector = get_qdrant_storage_inspector()

    inspection = inspector.inspect_document(
        manifest.document_id
    )

    verifier = ManifestVerifier()

    def compare(evidence):

        return verifier.verify(
            manifest,
            evidence,
            inspector.collection_name,
        )

    started = perf_counter()

    baseline = compare(inspection)

    comparison_ms = (
        perf_counter() - started
    ) * 1000

    checks = {
        "inspection_complete": (
            inspection.inspection_complete
        ),
        "expected_count_matches": (
            manifest.total_chunks
            == inspection.actual_count
        ),
        "exact_point_ids_match": (
            not baseline.missing_point_ids
            and not baseline.unexpected_point_ids
        ),
        "all_payload_hashes_match": (
            not baseline.payload_mismatch_ids
        ),
        "all_vectors_valid": (
            not baseline.invalid_vector_ids
        ),
        "baseline_consistent": (
            baseline.is_consistent
        ),
    }

    points = inspection.points

    if not points:

        raise RuntimeError(
            "Expected non-empty Qdrant storage."
        )

    first = points[0]

    # All following modifications affect only
    # in-memory inspection evidence.

    def with_points(new_points):

        return replace(
            inspection,
            points=tuple(new_points),
            count_before=len(new_points),
            count_after=len(new_points),
        )

    missing = compare(
        with_points(points[1:])
    )

    checks["missing_point_detected"] = (
        first.point_id
        in missing.missing_point_ids
        and not missing.is_consistent
    )

    changed_hash = sha256_json({
        "simulated": "modified payload"
    })

    modified = replace(
        first,
        payload_sha256=changed_hash,
    )

    payload_mismatch = compare(
        with_points(
            (modified,) + points[1:]
        )
    )

    checks["payload_mismatch_detected"] = (
        first.point_id
        in payload_mismatch.payload_mismatch_ids
        and not payload_mismatch.is_consistent
    )

    invalid = replace(
        first,
        vector_valid=False,
        vector_norm=0.0,
        vector_error="Simulated invalid vector",
    )

    invalid_vector = compare(
        with_points(
            (invalid,) + points[1:]
        )
    )

    checks["invalid_vector_detected"] = (
        first.point_id
        in invalid_vector.invalid_vector_ids
        and not invalid_vector.is_consistent
    )

    unexpected_id = str(
        uuid5(
            NAMESPACE_URL,
            manifest.document_id
            +"-simulated-unexpected",
        )
    )

    unexpected = replace(
        first,
        point_id=unexpected_id,
    )

    equal_count = compare(
        with_points(
            (unexpected,) + points[1:]
        )
    )

    checks["equal_count_mismatch_detected"] = (
        equal_count.expected_count
        == equal_count.actual_count
        and first.point_id
        in equal_count.missing_point_ids
        and unexpected_id
        in equal_count.unexpected_point_ids
        and not equal_count.is_consistent
    )

    repeated = compare(inspection)

    checks["original_evidence_unchanged"] = (
        repeated == baseline
    )

    final_inspection = (
        inspector.inspect_document(
            manifest.document_id
        )
    )

    checks["real_storage_still_consistent"] = (
        compare(final_inspection).is_consistent
    )

    return {
        "document_id": manifest.document_id,
        "filename": pdf.name,
        "expected_chunks": manifest.total_chunks,
        "actual_points": inspection.actual_count,
        "manifest_build_ms": round(
            manifest_build_ms, 6
        ),
        "storage_inspection_ms": (
            inspection.total_ms
        ),
        "manifest_comparison_ms": round(
            comparison_ms, 6
        ),
        "baseline": baseline.model_dump(
            mode="json"
        ),
        "fault_simulation_mode": "in_memory",
        "checks": checks,
        "passed_checks": sum(checks.values()),
        "total_checks": len(checks),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path(
            "data/sample_pdfs/sample.pdf"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/evaluation/"
            "manifest_verification_experiment.json"
        ),
    )

    args = parser.parse_args()

    if args.pdf.resolve() == args.output.resolve():

        parser.error(
            "Output cannot overwrite the input PDF."
        )

    report = run_experiment(args.pdf)

    print("MANIFEST VERIFICATION EXPERIMENT")
    print("=" * 65)

    for key in (
        "filename",
        "document_id",
        "expected_chunks",
        "actual_points",
        "manifest_build_ms",
        "storage_inspection_ms",
        "manifest_comparison_ms",
        "fault_simulation_mode",
    ):

        print(f"{key}: {report[key]}")

    print()
    print("VALIDATION")
    print("-" * 65)

    for name, passed in report["checks"].items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:<5} | {name}")

    print()

    print(
        f"Passed: {report['passed_checks']}/"
        f"{report['total_checks']}"
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(f"Report saved to: {args.output}")

    if (
        report["passed_checks"]
        != report["total_checks"]
    ):

        raise SystemExit(1)


if __name__ == "__main__":

    main()
