
import json

from pathlib import Path
from time import perf_counter

from backend.core.config import settings

from backend.registry.configuration import (
    get_processing_configuration,
    sha256_json,
    is_valid_sha256,
)


def main():

    baseline = get_processing_configuration()

    scenarios = [

        (
            "identical_configuration",
            {},
            False,
        ),

        (
            "smaller_chunks",
            {
                "chunk_target_tokens": 128,
                "chunk_max_tokens": 192,
                "chunk_overlap_tokens": 32,
            },
            True,
        ),

        (
            "no_overlap",
            {
                "chunk_overlap_tokens": 0,
            },
            True,
        ),

        (
            "different_extraction_strategy",
            {
                "pdf_extraction_strategy": "blocks",
            },
            True,
        ),

        (
            "new_embedding_revision",
            {
                "embedding_model_revision": (
                    "a" * 40
                ),
            },
            True,
        ),

        (
            "new_preprocessing_version",
            {
                "preprocessing_version": "2.0.0",
            },
            True,
        ),

        (
            "new_payload_schema",
            {
                "indexing_payload_schema_version": (
                    "2.0.0"
                ),
            },
            True,
        ),

        (
            "different_collection",
            {
                "qdrant_collection": (
                    "scholar_documents_v2"
                ),
            },
            True,
        ),

        (
            "different_qdrant_url",
            {
                "qdrant_url": (
                    "http://localhost:6333"
                ),
            },
            False,
        ),

        (
            "different_embedding_batch",
            {
                "embedding_batch_size": 4,
            },
            False,
        ),

        (
            "different_indexing_batch",
            {
                "indexing_batch_size": 16,
            },
            False,
        ),

        (
            "different_query_instruction_setting",
            {
                "embedding_use_query_instruction": (
                    False
                ),
            },
            False,
        ),

        (
            "different_generation_model",
            {
                "ollama_model": "qwen3:4b",
            },
            False,
        ),

    ]

    results = []

    print(
        "PROCESSING CONFIGURATION "
        "FINGERPRINT EXPERIMENT"
    )

    print("=" * 75)

    print(
        "Baseline fingerprint:",
        baseline.fingerprint,
    )

    print()

    for name, updates, expected_change in scenarios:

        modified = settings.model_copy(
            update=updates
        )

        candidate = get_processing_configuration(
            modified
        )

        changed = (
            candidate.fingerprint
            != baseline.fingerprint
        )

        passed = (
            changed == expected_change
        )

        result = {
            "scenario": name,
            "updates": updates,
            "expected_change": expected_change,
            "actual_change": changed,
            "fingerprint": candidate.fingerprint,
            "passed": passed,
        }

        results.append(result)

        status = "PASS" if passed else "FAIL"

        action = (
            "INVALIDATE"
            if changed
            else "COMPATIBLE"
        )

        print(
            f"{status:5} | "
            f"{name:40} | "
            f"{action}"
        )

    checks = {

        "valid_baseline_sha256": (
            is_valid_sha256(
                baseline.fingerprint
            )
        ),

        "manifest_hash_matches": (
            sha256_json(baseline.manifest)
            == baseline.fingerprint
        ),

    }

    iterations = 1000

    started = perf_counter()

    repeated_fingerprints = {

        get_processing_configuration().fingerprint

        for _ in range(iterations)

    }

    elapsed = perf_counter() - started

    checks["repeated_hashes_deterministic"] = (
        repeated_fingerprints
        == {baseline.fingerprint}
    )

    print("\nDETERMINISM CHECKS")

    print("-" * 75)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:5} | {name}")

    mean_ms = (
        elapsed / iterations * 1000
    )

    print("\nPERFORMANCE")

    print("-" * 75)

    print("Iterations:", iterations)

    print(
        "Total seconds:",
        round(elapsed, 6),
    )

    print(
        "Mean fingerprint milliseconds:",
        round(mean_ms, 6),
    )

    passed_count = (
        sum(
            result["passed"]
            for result in results
        )
        +sum(checks.values())
    )

    total_count = (
        len(results)
        +len(checks)
    )

    report = {

        "baseline": baseline.to_dict(),

        "scenarios": results,

        "checks": checks,

        "performance": {

            "iterations": iterations,

            "total_seconds": round(
                elapsed,
                6,
            ),

            "mean_fingerprint_ms": round(
                mean_ms,
                6,
            ),

        },

        "passed_count": passed_count,

        "total_count": total_count,

        "passed": (
            passed_count == total_count
        ),

    }

    output = Path(
        "data/evaluation/"
        "configuration_fingerprint_experiment.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\nPassed: "
        f"{passed_count}/{total_count}"
    )

    print("Report saved to:", output)

    if not report["passed"]:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
