
import json

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from backend.core.config import settings

from backend.ingestion.pipeline import (
    DocumentIngestionPipeline,
)

from backend.indexing.point_builder import (
    PointBuilder,
)

from backend.registry.configuration import (
    get_processing_configuration,
    sha256_json,
)

from backend.registry.database import (
    RegistryDatabase,
)

from backend.registry.migrations import (
    RegistryMigrationManager,
)

from backend.registry.models import (
    DocumentRegistration,
    DocumentManifest,
    ChunkManifestEntry,
    DocumentStatus,
)

from backend.registry.repository import (
    DocumentRepository,
)

from backend.registry.exceptions import (
    RegistryStateTransitionError,
)


def main():

    pdf_path = Path(
        "data/sample_pdfs/sample.pdf"
    )

    pipeline = DocumentIngestionPipeline()

    ingestion = pipeline.ingest(
        pdf_path
    )

    metadata = ingestion.metadata

    configuration = (
        get_processing_configuration()
    )

    registration = DocumentRegistration(
        document_id=metadata.document_id,
        filename=metadata.filename,
        file_size_bytes=metadata.file_size_bytes,
        configuration_fingerprint=(
            configuration.fingerprint
        ),
        collection_name=settings.qdrant_collection,
    )

    builder = PointBuilder()

    entries = []

    started = perf_counter()

    for chunk in ingestion.chunks:

        payload = builder.build_payload(
            chunk
        )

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

    manifest = DocumentManifest(
        document_id=metadata.document_id,
        total_pages=metadata.total_pages,
        entries=tuple(entries),
    )

    manifest_generation_ms = (
        perf_counter() - started
    ) * 1000

    checks = {}

    with TemporaryDirectory() as directory:

        database = RegistryDatabase(
            db_path=(
                Path(directory)
                / "lifecycle_experiment.sqlite3"
            )
        )

        RegistryMigrationManager(
            database=database
        ).migrate()

        repository = DocumentRepository(
            database=database
        )

        document_id = metadata.document_id

        registered = repository.register(
            registration
        )

        checks["registered_pending"] = (
            registered.document.status
            == DocumentStatus.PENDING
        )

        first = repository.start_indexing(
            document_id
        )

        checks["first_attempt_claimed"] = (
            first.attempt_count == 1
        )

        started = perf_counter()

        saved = repository.save_manifest(
            document_id,
            first.attempt_count,
            manifest,
        )

        manifest_save_ms = (
            perf_counter() - started
        ) * 1000

        checks["manifest_count_correct"] = (
            saved.expected_chunks
            == len(ingestion.chunks)
        )

        checks["manifest_page_count_correct"] = (
            saved.total_pages
            == metadata.total_pages
        )

        checks["manifest_roundtrip"] = (
            repository.get_manifest(document_id)
            == manifest
        )

        duplicate = repository.save_manifest(
            document_id,
            first.attempt_count,
            manifest,
        )

        checks["manifest_save_idempotent"] = (
            duplicate == saved
        )

        failed = repository.mark_failed(
            document_id,
            first.attempt_count,
            "Simulated partial vector write failure",
        )

        checks["failure_recorded"] = (
            failed.status == DocumentStatus.FAILED
        )

        checks["failed_manifest_preserved"] = (
            repository.get_manifest(document_id)
            == manifest
        )

        second = repository.start_indexing(
            document_id
        )

        checks["retry_attempt_incremented"] = (
            second.attempt_count == 2
        )

        checks["retry_manifest_cleared"] = (
            repository.get_manifest(document_id)
            is None
        )

        try:

            repository.mark_failed(
                document_id,
                first.attempt_count,
                "Delayed stale worker update",
            )

            stale_rejected = False

        except RegistryStateTransitionError:

            stale_rejected = True

        checks["stale_attempt_rejected"] = (
            stale_rejected
        )

        repository.save_manifest(
            document_id,
            second.attempt_count,
            manifest,
        )

        checks["retry_manifest_saved"] = (
            repository.get_manifest(document_id)
            == manifest
        )

        # This is a repository-only experiment.
        # The manifest below represents simulated
        # external verification, not actual Qdrant
        # verification.

        started = perf_counter()

        completed = repository.mark_indexed(
            document_id,
            second.attempt_count,
            manifest,
        )

        completion_ms = (
            perf_counter() - started
        ) * 1000

        checks["simulated_completion_recorded"] = (
            completed.is_indexed
        )

        checks["completion_attempt_correct"] = (
            completed.attempt_count == 2
        )

        checks["completion_timestamp_present"] = (
            completed.indexed_at is not None
        )

        reopened = DocumentRepository(
            database=RegistryDatabase(
                db_path=database.db_path
            )
        )

        checks["persistent_completed_document"] = (
            reopened.require_document(document_id)
            == completed
        )

        checks["persistent_manifest"] = (
            reopened.get_manifest(document_id)
            == manifest
        )

        events = reopened.list_events(
            document_id
        )

        expected_events = [
            "registered",
            "indexing_started",
            "manifest_saved",
            "indexing_failed",
            "indexing_started",
            "manifest_saved",
            "indexing_completed",
        ]

        checks["complete_event_history"] = (
            [event.event_type for event in events]
            == expected_events
        )

        checks["database_integrity"] = (
            database.integrity_check()
        )

        event_history = [
            event.model_dump(mode="json")
            for event in events
        ]

        final_document = completed.model_dump(
            mode="json"
        )

    performance = {
        "manifest_generation_ms": round(
            manifest_generation_ms, 6
        ),
        "manifest_save_ms": round(
            manifest_save_ms, 6
        ),
        "completion_ms": round(
            completion_ms, 6
        ),
    }

    report = {
        "document_id": metadata.document_id,
        "filename": metadata.filename,
        "total_pages": metadata.total_pages,
        "total_chunks": manifest.total_chunks,
        "checks": checks,
        "performance": performance,
        "final_document": final_document,
        "event_history": event_history,
        "manifest": manifest.model_dump(
            mode="json"
        ),
        "verification_mode": "simulated",
        "production_database_modified": False,
        "qdrant_modified": False,
        "embeddings_generated": False,
        "passed": all(checks.values()),
    }

    print("REGISTRY LIFECYCLE EXPERIMENT")

    print("=" * 70)

    print("Filename:", metadata.filename)

    print("Pages:", metadata.total_pages)

    print("Manifest entries:", manifest.total_chunks)

    print("\nVALIDATION")

    print("-" * 70)

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{status:5} | {name}")

    print("\nEVENT HISTORY")

    print("-" * 70)

    for event in event_history:

        print(
            event["event_id"],
            event["event_type"],
            event["previous_status"],
            "->",
            event["new_status"],
        )

    print("\nPERFORMANCE")

    print("-" * 70)

    for name, value in performance.items():

        print(f"{name}: {value}")

    output = Path(
        "data/evaluation/"
        "registry_lifecycle_experiment.json"
    )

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

    print(
        f"\nPassed: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    print("Verification mode: simulated")

    print("Report saved to:", output)

    if not report["passed"]:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
