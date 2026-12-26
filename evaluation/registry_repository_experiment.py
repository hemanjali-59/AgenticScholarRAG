
import json

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from statistics import mean, median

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

from backend.registry.database import (
    RegistryDatabase,
)

from backend.registry.migrations import (
    RegistryMigrationManager,
)

from backend.registry.models import (
    DocumentRegistration,
    DocumentStatus,
)

from backend.registry.repository import (
    DocumentRepository,
)


def main():

    pdf_path = Path(
        "data/sample_pdfs/sample.pdf"
    )

    PDFValidator().validate(pdf_path)

    document_id = (
        DocumentFingerprinter().generate(
            pdf_path
        )
    )

    configuration = (
        get_processing_configuration()
    )

    registration = DocumentRegistration(
        document_id=document_id,
        filename=pdf_path.name,
        file_size_bytes=pdf_path.stat().st_size,
        configuration_fingerprint=(
            configuration.fingerprint
        ),
        collection_name=(
            settings.qdrant_collection
        ),
    )

    checks = {}

    duplicate_latencies = []

    with TemporaryDirectory() as directory:

        database = RegistryDatabase(
            db_path=(
                Path(directory)
                / "repository_experiment.sqlite3"
            )
        )

        RegistryMigrationManager(
            database=database
        ).migrate()

        repository = DocumentRepository(
            database=database
        )

        started = perf_counter()

        first = repository.register(
            registration
        )

        registration_ms = (
            perf_counter() - started
        ) * 1000

        checks["first_registration_created"] = (
            first.created
        )

        checks["initial_pending_status"] = (
            first.document.status
            == DocumentStatus.PENDING
        )

        checks["document_identity_preserved"] = (
            first.document.document_id
            == document_id
        )

        checks["configuration_preserved"] = (
            first.document.configuration_fingerprint
            == configuration.fingerprint
        )

        checks["registration_event_created"] = (
            len(
                repository.list_events(document_id)
            ) == 1
        )

        duplicate_results = []

        for _ in range(100):

            started = perf_counter()

            result = repository.register(
                registration
            )

            elapsed_ms = (
                perf_counter() - started
            ) * 1000

            duplicate_latencies.append(
                elapsed_ms
            )

            duplicate_results.append(
                result
            )

        checks["all_duplicates_detected"] = all(
            not result.created
            for result in duplicate_results
        )

        checks["all_configurations_match"] = all(
            result.configuration_matches
            for result in duplicate_results
        )

        checks["original_record_preserved"] = all(
            result.document == first.document
            for result in duplicate_results
        )

        renamed = repository.register(
            registration.model_copy(
                update={
                    "filename": "renamed_sample.pdf"
                }
            )
        )

        checks["renamed_duplicate_detected"] = (
            not renamed.created
            and not renamed.filename_matches
            and renamed.configuration_matches
        )

        checks["original_filename_preserved"] = (
            renamed.document.filename
            == pdf_path.name
        )

        changed_configuration = (
            get_processing_configuration(
                settings.model_copy(
                    update={
                        "chunk_target_tokens": 256
                    }
                )
            )
        )

        stale = repository.register(
            registration.model_copy(
                update={
                    "configuration_fingerprint": (
                        changed_configuration.fingerprint
                    )
                }
            )
        )

        checks["configuration_mismatch_detected"] = (
            not stale.created
            and not stale.configuration_matches
        )

        checks["single_document_record"] = (
            repository.count_documents() == 1
        )

        checks["single_registration_event"] = (
            len(
                repository.list_events(document_id)
            ) == 1
        )

        reopened = DocumentRepository(
            database=RegistryDatabase(
                db_path=database.db_path
            )
        )

        checks["persistent_document_record"] = (
            reopened.require_document(document_id)
            == first.document
        )

        checks["persistent_registration_event"] = (
            len(
                reopened.list_events(document_id)
            ) == 1
        )

        checks["database_integrity"] = (
            database.integrity_check()
        )

        checks["not_prematurely_indexed"] = (
            not reopened.require_document(
                document_id
            ).is_indexed
        )

    performance = {
        "initial_registration_ms": round(
            registration_ms, 6
        ),
        "duplicate_iterations": len(
            duplicate_latencies
        ),
        "duplicate_mean_ms": round(
            mean(duplicate_latencies), 6
        ),
        "duplicate_median_ms": round(
            median(duplicate_latencies), 6
        ),
        "duplicate_minimum_ms": round(
            min(duplicate_latencies), 6
        ),
        "duplicate_maximum_ms": round(
            max(duplicate_latencies), 6
        ),
    }

    print("REGISTRY REPOSITORY EXPERIMENT")

    print("=" * 70)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:5} | {name}")

    print("\nPERFORMANCE")

    print("-" * 70)

    for name, value in performance.items():

        print(f"{name}: {value}")

    report = {
        "document_id": document_id,
        "configuration_fingerprint": (
            configuration.fingerprint
        ),
        "checks": checks,
        "performance": performance,
        "passed": all(checks.values()),
        "production_database_modified": False,
        "qdrant_modified": False,
        "embeddings_generated": False,
    }

    output = Path(
        "data/evaluation/"
        "registry_repository_experiment.json"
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

    print("Report saved to:", output)

    if not report["passed"]:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
