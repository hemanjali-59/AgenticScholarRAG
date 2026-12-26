
import json

from pathlib import Path
from time import perf_counter

from backend.core.config import settings

from backend.ingestion.validator import (
    PDFValidator,
)

from backend.ingestion.fingerprint import (
    DocumentFingerprinter,
)

from backend.registry.configuration import (
    get_processing_configuration,
)

from backend.registry.models import (
    DocumentRegistration,
    RegisteredDocument,
    DocumentStatus,
    RegistrationResult,
)


def main():

    path = Path(
        "data/sample_pdfs/sample.pdf"
    )

    started = perf_counter()

    validator = PDFValidator()

    validator.validate(path)

    fingerprinter = DocumentFingerprinter()

    document_id = fingerprinter.generate(
        path
    )

    configuration = (
        get_processing_configuration()
    )

    registration = DocumentRegistration(
        document_id=document_id,
        filename=path.name,
        file_size_bytes=path.stat().st_size,
        configuration_fingerprint=(
            configuration.fingerprint
        ),
        collection_name=(
            settings.qdrant_collection
        ),
    )

    document = RegisteredDocument(
        **registration.model_dump()
    )

    result = RegistrationResult(
        document=document,
        created=True,
        configuration_matches=True,
        filename_matches=True,
    )

    elapsed = perf_counter() - started

    reconstructed = (
        RegisteredDocument.model_validate_json(
            document.model_dump_json()
        )
    )

    checks = {

        "document_identity_preserved": (
            document.document_id
            == document_id
        ),

        "configuration_identity_preserved": (
            document.configuration_fingerprint
            == configuration.fingerprint
        ),

        "filename_preserved": (
            document.filename
            == path.name
        ),

        "file_size_preserved": (
            document.file_size_bytes
            == path.stat().st_size
        ),

        "collection_preserved": (
            document.collection_name
            == settings.qdrant_collection
        ),

        "initial_pending_state": (
            document.status
            == DocumentStatus.PENDING
        ),

        "zero_indexing_attempts": (
            document.attempt_count == 0
        ),

        "zero_expected_chunks": (
            document.expected_chunks == 0
        ),

        "not_marked_indexed": (
            not document.is_indexed
        ),

        "valid_registration_result": (
            result.created
            and result.configuration_matches
            and result.filename_matches
        ),

        "json_roundtrip": (
            reconstructed == document
        ),

    }

    print("REGISTRY MODEL EXPERIMENT")

    print("=" * 65)

    print(
        json.dumps(
            result.model_dump(mode="json"),
            indent=2,
        )
    )

    print("\nVALIDATION")

    print("-" * 65)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:5} | {name}")

    report = {
        "registration": (
            result.model_dump(mode="json")
        ),
        "checks": checks,
        "elapsed_seconds": round(
            elapsed,
            6,
        ),
        "passed": all(checks.values()),
        "database_modified": False,
    }

    output = Path(
        "data/evaluation/"
        "registry_model_experiment.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(
        f"\nPassed: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    print(
        "Elapsed seconds:",
        round(elapsed, 6),
    )

    print("Report saved to:", output)

    if not report["passed"]:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
