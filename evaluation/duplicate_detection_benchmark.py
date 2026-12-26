
import argparse
import json
import math
import shutil
import statistics
import tempfile

from pathlib import Path
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

from backend.registry.database import (
    RegistryDatabase,
)

from backend.registry.migrations import (
    RegistryMigrationManager,
)

from backend.registry.repository import (
    DocumentRepository,
)

from backend.registry.configuration import (
    ProcessingConfiguration,
)

from backend.registry.duplicate_service import (
    DuplicateDetectionService,
)

from backend.registry.duplicate_models import (
    DuplicateDecision,
)

from backend.registry.models import (
    DocumentRegistration,
    DocumentManifest,
    ChunkManifestEntry,
)


def percentile(values, percent):

    ordered = sorted(values)

    position = (
        len(ordered) - 1
    ) * percent / 100

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:

        return ordered[lower]

    weight = position - lower

    return (
        ordered[lower] * (1 - weight)
        +ordered[upper] * weight
    )


def summarize(values):

    return {
        "count": len(values),
        "mean_ms": round(
            statistics.mean(values), 6
        ),
        "median_ms": round(
            statistics.median(values), 6
        ),
        "minimum_ms": round(
            min(values), 6
        ),
        "maximum_ms": round(
            max(values), 6
        ),
        "p95_ms": round(
            percentile(values, 95), 6
        ),
        "p99_ms": round(
            percentile(values, 99), 6
        ),
        "stddev_ms": round(
            statistics.pstdev(values), 6
        ),
    }


def benchmark_scenario(
    name,
    service,
    pdf,
    expected_decision,
    iterations,
    warmup,
):

    for _ in range(warmup):

        result = service.detect(pdf)

        if result.decision != expected_decision:

            raise AssertionError(
                f"Unexpected warmup decision: "
                f"{result.decision}"
            )

    measurements = {
        "validation_ms": [],
        "fingerprint_ms": [],
        "lookup_and_classification_ms": [],
        "total_ms": [],
    }

    correct_decisions = 0

    for _ in range(iterations):

        report = service.detect_with_metrics(
            pdf
        )

        result = report["result"]

        if result.decision == expected_decision:

            correct_decisions += 1

        if result.safe_to_skip:

            raise AssertionError(
                "Registry-only detection must "
                "never authorize safe skipping."
            )

        for key in measurements:

            measurements[key].append(
                report["metrics"][key]
            )

    summary = {
        key: summarize(values)
        for key, values in measurements.items()
    }

    return {
        "scenario": name,
        "expected_decision": (
            expected_decision.value
        ),
        "iterations": iterations,
        "warmup_iterations": warmup,
        "correct_decisions": correct_decisions,
        "accuracy_percentage": round(
            correct_decisions
            / iterations
            * 100,
            4,
        ),
        "latency": summary,
        "raw_measurements": measurements,
    }


def build_simulated_manifest(document_id):

    return DocumentManifest(
        document_id=document_id,
        total_pages=1,
        entries=(
            ChunkManifestEntry(
                document_id=document_id,
                chunk_id=str(
                    uuid5(
                        NAMESPACE_URL,
                        document_id,
                    )
                ),
                chunk_index=0,
                page_number=1,
                payload_sha256="c" * 64,
            ),
        ),
    )


def run_benchmark(
    pdf,
    iterations,
    warmup,
):

    started = perf_counter()

    scenarios = []

    checks = {}

    with tempfile.TemporaryDirectory(
        prefix="scholarrag_duplicate_"
    ) as directory:

        root = Path(directory)

        database = RegistryDatabase(
            db_path=root / "benchmark.sqlite3"
        )

        RegistryMigrationManager(
            database=database
        ).migrate()

        repository = DocumentRepository(
            database=database
        )

        service = DuplicateDetectionService(
            repository=repository
        )

        candidate = service.build_candidate(
            pdf
        )

        document_id = candidate.document_id

        def measure(
            name,
            path,
            expected,
        ):

            report = benchmark_scenario(
                name=name,
                service=service,
                pdf=path,
                expected_decision=expected,
                iterations=iterations,
                warmup=warmup,
            )

            scenarios.append(report)

            print(
                f"Completed: {name}"
            )

        # Scenario 1: Unregistered document.

        measure(
            "unregistered_document",
            pdf,
            DuplicateDecision.NEW_DOCUMENT,
        )

        checks["detection_does_not_register"] = (
            repository.count_documents() == 0
        )

        # Register the document explicitly.

        registration = repository.register(
            DocumentRegistration(
                **candidate.model_dump()
            )
        )

        checks["registration_created"] = (
            registration.created
        )

        # Scenario 2: Pending document.

        measure(
            "pending_document",
            pdf,
            DuplicateDecision.PENDING_DOCUMENT,
        )

        # Scenario 3: Renamed identical file.

        renamed = root / "renamed_sample.pdf"

        shutil.copyfile(
            pdf,
            renamed,
        )

        measure(
            "renamed_duplicate",
            renamed,
            DuplicateDecision.PENDING_DOCUMENT,
        )

        renamed_result = service.detect(
            renamed
        )

        checks["renamed_identity_preserved"] = (
            renamed_result.document_id
            == document_id
        )

        checks["canonical_filename_preserved"] = (
            renamed_result.canonical_filename
            == pdf.name
        )

        checks["filename_change_detected"] = (
            renamed_result.filename_changed
        )

        # Scenario 4: Active indexing attempt.

        active = repository.start_indexing(
            document_id
        )

        measure(
            "indexing_document",
            pdf,
            DuplicateDecision.INDEXING_IN_PROGRESS,
        )

        # Scenario 5: Failed indexing attempt.

        repository.mark_failed(
            document_id,
            active.attempt_count,
            "Simulated benchmark failure",
        )

        measure(
            "failed_document",
            pdf,
            DuplicateDecision.RETRY_REQUIRED,
        )

        # Scenario 6: Simulated indexed state.
        #
        # This intentionally does not access Qdrant.
        # The manifest is synthetic and exists only
        # to exercise the SQLite lifecycle.

        active = repository.start_indexing(
            document_id
        )

        manifest = build_simulated_manifest(
            document_id
        )

        repository.save_manifest(
            document_id,
            active.attempt_count,
            manifest,
        )

        repository.mark_indexed(
            document_id,
            active.attempt_count,
            manifest,
        )

        measure(
            "indexed_document",
            pdf,
            DuplicateDecision.VERIFICATION_REQUIRED,
        )

        indexed_result = service.detect(pdf)

        checks["indexed_requires_verification"] = (
            indexed_result.requires_storage_verification
        )

        checks["indexed_not_safe_to_skip"] = (
            not indexed_result.safe_to_skip
        )

        # Configuration mismatch.

        modified_manifest = (
            service.configuration.manifest
        )

        modified_manifest["chunking"][
            "target_tokens"
        ] = 256

        modified_configuration = (
            ProcessingConfiguration.from_manifest(
                modified_manifest
            )
        )

        changed_service = (
            DuplicateDetectionService(
                repository=repository,
                configuration=modified_configuration,
            )
        )

        changed_result = changed_service.detect(
            pdf
        )

        checks["configuration_mismatch_detected"] = (
            changed_result.decision
            == DuplicateDecision.CONFIGURATION_MISMATCH
        )

        # Reopen the persistent database.

        reopened_repository = DocumentRepository(
            database=RegistryDatabase(
                db_path=database.db_path
            )
        )

        reopened_service = (
            DuplicateDetectionService(
                repository=reopened_repository
            )
        )

        reopened_result = reopened_service.detect(
            pdf
        )

        checks["persistent_duplicate_detected"] = (
            reopened_result.is_duplicate
        )

        checks["persistent_decision_preserved"] = (
            reopened_result == indexed_result
        )

        checks["single_document_record"] = (
            reopened_repository.count_documents()
            == 1
        )

        checks["audit_event_count_preserved"] = (
            len(
                reopened_repository.list_events(
                    document_id
                )
            ) == 6
        )

        checks["database_integrity"] = (
            database.integrity_check()
        )

        with database.connection() as connection:

            violations = connection.execute(
                "PRAGMA foreign_key_check"
            ).fetchall()

        checks["foreign_key_integrity"] = (
            violations == []
        )

        checks["all_decisions_correct"] = all(
            scenario["accuracy_percentage"] == 100
            for scenario in scenarios
        )

        pooled = [
            value
            for scenario in scenarios
            for value in scenario[
                "raw_measurements"
            ]["total_ms"]
        ]

        pooled_summary = summarize(pooled)

        checks["all_scenarios_p95_below_1_second"] = all(
            scenario["latency"]["total_ms"][
                "p95_ms"
            ] < 1000
            for scenario in scenarios
        )

        return {
            "document": {
                "filename": pdf.name,
                "document_id": document_id,
                "file_size_bytes": (
                    candidate.file_size_bytes
                ),
            },
            "benchmark": {
                "scenario_count": len(scenarios),
                "iterations_per_scenario": iterations,
                "warmup_per_scenario": warmup,
                "total_measured_iterations": (
                    len(pooled)
                ),
                "verification_mode": "simulated",
                "database_mode": "temporary",
                "qdrant_accessed": False,
                "embedding_generated": False,
            },
            "scenarios": scenarios,
            "pooled_latency": pooled_summary,
            "checks": checks,
            "passed_checks": sum(
                checks.values()
            ),
            "total_checks": len(checks),
            "elapsed_seconds": round(
                perf_counter() - started,
                6,
            ),
        }


def print_report(report):

    print()
    print("DUPLICATE DETECTION BENCHMARK")
    print("=" * 90)

    document = report["document"]

    print(
        f"Filename: {document['filename']}"
    )

    print(
        f"File size: "
        f"{document['file_size_bytes']:,} bytes"
    )

    print(
        f"Measured iterations: "
        f"{report['benchmark']['total_measured_iterations']}"
    )

    print()
    print(
        f"{'Scenario':<26}"
        f"{'Mean':>10}"
        f"{'Median':>10}"
        f"{'P95':>10}"
        f"{'P99':>10}"
        f"{'Accuracy':>12}"
    )

    print("-" * 78)

    for scenario in report["scenarios"]:

        latency = scenario["latency"][
            "total_ms"
        ]

        print(
            f"{scenario['scenario']:<26}"
            f"{latency['mean_ms']:>10.3f}"
            f"{latency['median_ms']:>10.3f}"
            f"{latency['p95_ms']:>10.3f}"
            f"{latency['p99_ms']:>10.3f}"
            f"{scenario['accuracy_percentage']:>11.1f}%"
        )

    print()
    print("POOLED LATENCY (milliseconds)")
    print("-" * 60)

    for key, value in report[
        "pooled_latency"
    ].items():

        print(f"{key}: {value}")

    print()
    print("VALIDATION")
    print("-" * 60)

    for name, passed in report[
        "checks"
    ].items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:<5} | {name}")

    print()

    print(
        f"Passed: "
        f"{report['passed_checks']}/"
        f"{report['total_checks']}"
    )

    print(
        f"Elapsed seconds: "
        f"{report['elapsed_seconds']}"
    )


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
        "--iterations",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/evaluation/"
            "duplicate_detection_benchmark.json"
        ),
    )

    args = parser.parse_args()

    if args.iterations < 1:

        parser.error(
            "Iterations must be positive."
        )

    if args.warmup < 0:

        parser.error(
            "Warmup cannot be negative."
        )

    if args.pdf.resolve() == args.output.resolve():

        parser.error(
            "Output cannot overwrite the input PDF."
        )

    report = run_benchmark(
        pdf=args.pdf,
        iterations=args.iterations,
        warmup=args.warmup,
    )

    print_report(report)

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

    print(
        f"Report saved to: {args.output}"
    )

    if (
        report["passed_checks"]
        != report["total_checks"]
    ):

        raise SystemExit(1)


if __name__ == "__main__":

    main()
