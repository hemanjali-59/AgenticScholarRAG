
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import NAMESPACE_URL, uuid5

import pytest

from backend.registry.database import (
    RegistryDatabase,
)

from backend.registry.migrations import (
    RegistryMigrationManager,
)

from backend.registry.repository import (
    DocumentRepository,
)

from backend.registry.models import (
    DocumentRegistration,
    DocumentStatus,
    DocumentManifest,
    ChunkManifestEntry,
)

from backend.registry.exceptions import (
    RegistryRepositoryError,
    RegistryDocumentNotFoundError,
    RegistryRecordError,
    RegistryStateTransitionError,
)

DOCUMENT_ID = "a" * 64

CONFIGURATION_HASH = "b" * 64


@pytest.fixture
def database(tmp_path):

    db = RegistryDatabase(
        db_path=tmp_path / "lifecycle.sqlite3"
    )

    RegistryMigrationManager(
        database=db
    ).migrate()

    return db


@pytest.fixture
def repository(database):

    repo = DocumentRepository(
        database=database
    )

    repo.register(
        DocumentRegistration(
            document_id=DOCUMENT_ID,
            filename="sample.pdf",
            file_size_bytes=1024,
            configuration_fingerprint=(
                CONFIGURATION_HASH
            ),
            collection_name="scholar_documents",
        )
    )

    return repo


def make_manifest(
    document_id=DOCUMENT_ID,
    total_chunks=3,
    payload_hash="c" * 64,
):

    return DocumentManifest(
        document_id=document_id,
        total_pages=total_chunks,
        entries=tuple(
            ChunkManifestEntry(
                document_id=document_id,
                chunk_id=str(
                    uuid5(
                        NAMESPACE_URL,
                        f"{document_id}-{index}",
                    )
                ),
                chunk_index=index,
                page_number=index + 1,
                payload_sha256=payload_hash,
            )
            for index in range(total_chunks)
        ),
    )


def start(repository):

    return repository.start_indexing(
        DOCUMENT_ID
    )


def prepare(repository):

    document = start(repository)

    manifest = make_manifest()

    repository.save_manifest(
        DOCUMENT_ID,
        document.attempt_count,
        manifest,
    )

    return document.attempt_count, manifest


def complete(repository):

    attempt, manifest = prepare(
        repository
    )

    return repository.mark_indexed(
        DOCUMENT_ID,
        attempt,
        manifest,
    )


def test_start_indexing(repository):

    document = start(repository)

    assert document.status == DocumentStatus.INDEXING

    assert document.attempt_count == 1

    assert document.expected_chunks == 0

    assert document.last_error is None

    assert document.indexed_at is None


def test_start_event(repository):

    start(repository)

    events = repository.list_events(
        DOCUMENT_ID
    )

    assert len(events) == 2

    event = events[-1]

    assert event.event_type == "indexing_started"

    assert event.previous_status == DocumentStatus.PENDING

    assert event.new_status == DocumentStatus.INDEXING

    assert event.details["attempt"] == 1

    assert event.details["retry"] is False


def test_active_attempt_cannot_restart(repository):

    start(repository)

    with pytest.raises(
        RegistryStateTransitionError
    ):

        start(repository)

    assert (
        repository.require_document(
            DOCUMENT_ID
        ).attempt_count == 1
    )


def test_indexed_document_cannot_restart(repository):

    complete(repository)

    with pytest.raises(
        RegistryStateTransitionError
    ):

        start(repository)


def test_missing_document_cannot_start(repository):

    with pytest.raises(
        RegistryDocumentNotFoundError
    ):

        repository.start_indexing(
            "d" * 64
        )


def test_pending_manifest_is_none(repository):

    assert repository.get_manifest(
        DOCUMENT_ID
    ) is None


def test_indexing_manifest_initially_none(repository):

    start(repository)

    assert repository.get_manifest(
        DOCUMENT_ID
    ) is None


def test_save_manifest(repository):

    document = start(repository)

    manifest = make_manifest()

    updated = repository.save_manifest(
        DOCUMENT_ID,
        document.attempt_count,
        manifest,
    )

    assert updated.expected_chunks == 3

    assert updated.total_pages == 3

    assert updated.status == DocumentStatus.INDEXING

    assert repository.get_manifest(
        DOCUMENT_ID
    ) == manifest


def test_manifest_event(repository):

    prepare(repository)

    event = repository.list_events(
        DOCUMENT_ID
    )[-1]

    assert event.event_type == "manifest_saved"

    assert event.details["expected_chunks"] == 3

    assert event.details["attempt"] == 1


def test_idempotent_manifest_save(repository):

    attempt, manifest = prepare(
        repository
    )

    first = repository.require_document(
        DOCUMENT_ID
    )

    second = repository.save_manifest(
        DOCUMENT_ID,
        attempt,
        manifest,
    )

    assert first == second

    assert len(
        repository.list_events(DOCUMENT_ID)
    ) == 3


def test_conflicting_manifest_rejected(repository):

    attempt, manifest = prepare(
        repository
    )

    with pytest.raises(
        RegistryStateTransitionError
    ):

        repository.save_manifest(
            DOCUMENT_ID,
            attempt,
            make_manifest(
                payload_hash="d" * 64
            ),
        )

    assert repository.get_manifest(
        DOCUMENT_ID
    ) == manifest


def test_foreign_manifest_rejected(repository):

    start(repository)

    with pytest.raises(
        RegistryRepositoryError
    ):

        repository.save_manifest(
            DOCUMENT_ID,
            1,
            make_manifest(
                document_id="d" * 64
            ),
        )


def test_invalid_manifest_type(repository):

    start(repository)

    with pytest.raises(
        RegistryRepositoryError
    ):

        repository.save_manifest(
            DOCUMENT_ID,
            1,
            {},
        )


def test_constructed_invalid_manifest(repository):

    start(repository)

    invalid = make_manifest().model_copy(
        update={"entries": ()}
    )

    with pytest.raises(
        RegistryRepositoryError
    ):

        repository.save_manifest(
            DOCUMENT_ID,
            1,
            invalid,
        )


def test_pending_document_cannot_save_manifest(repository):

    with pytest.raises(
        RegistryStateTransitionError
    ):

        repository.save_manifest(
            DOCUMENT_ID,
            1,
            make_manifest(),
        )


def test_mark_indexed(repository):

    document = complete(repository)

    assert document.is_indexed

    assert document.indexed_at is not None

    assert document.expected_chunks == 3

    assert document.last_error is None

    assert document.attempt_count == 1


def test_completion_event(repository):

    complete(repository)

    event = repository.list_events(
        DOCUMENT_ID
    )[-1]

    assert event.event_type == "indexing_completed"

    assert event.new_status == DocumentStatus.INDEXED

    assert event.details["verified_chunks"] == 3


def test_completion_without_manifest_rejected(repository):

    start(repository)

    with pytest.raises(
        RegistryStateTransitionError
    ):

        repository.mark_indexed(
            DOCUMENT_ID,
            1,
            make_manifest(),
        )


def test_completion_with_wrong_manifest_rejected(repository):

    attempt, manifest = prepare(
        repository
    )

    with pytest.raises(
        RegistryStateTransitionError
    ):

        repository.mark_indexed(
            DOCUMENT_ID,
            attempt,
            make_manifest(
                payload_hash="d" * 64
            ),
        )

    assert repository.get_manifest(
        DOCUMENT_ID
    ) == manifest

    assert repository.require_document(
        DOCUMENT_ID
    ).status == DocumentStatus.INDEXING


def test_repeated_completion_rejected(repository):

    complete(repository)

    with pytest.raises(
        RegistryStateTransitionError
    ):

        repository.mark_indexed(
            DOCUMENT_ID,
            1,
            make_manifest(),
        )


def test_mark_failed(repository):

    start(repository)

    document = repository.mark_failed(
        DOCUMENT_ID,
        1,
        "Simulated embedding failure",
    )

    assert document.status == DocumentStatus.FAILED

    assert document.is_retryable

    assert document.last_error == (
        "Simulated embedding failure"
    )

    assert document.attempt_count == 1


def test_failure_event(repository):

    start(repository)

    repository.mark_failed(
        DOCUMENT_ID,
        1,
        "Simulated failure",
    )

    event = repository.list_events(
        DOCUMENT_ID
    )[-1]

    assert event.event_type == "indexing_failed"

    assert event.new_status == DocumentStatus.FAILED

    assert event.details["error"] == (
        "Simulated failure"
    )


@pytest.mark.parametrize(
    "error",
    ["", " ", None, 123],
)
def test_invalid_failure_error(repository, error):

    start(repository)

    with pytest.raises(
        RegistryRepositoryError
    ):

        repository.mark_failed(
            DOCUMENT_ID,
            1,
            error,
        )


def test_failure_error_length_limit(repository):

    start(repository)

    document = repository.mark_failed(
        DOCUMENT_ID,
        1,
        "x" * 5000,
    )

    assert len(document.last_error) == 4096


def test_failed_manifest_preserved(repository):

    attempt, manifest = prepare(
        repository
    )

    repository.mark_failed(
        DOCUMENT_ID,
        attempt,
        "Partial indexing failure",
    )

    assert repository.get_manifest(
        DOCUMENT_ID
    ) == manifest


def test_retry_failed_document(repository):

    start(repository)

    repository.mark_failed(
        DOCUMENT_ID,
        1,
        "First attempt failed",
    )

    document = start(repository)

    assert document.status == DocumentStatus.INDEXING

    assert document.attempt_count == 2

    assert document.last_error is None


def test_retry_clears_old_manifest(repository):

    attempt, manifest = prepare(
        repository
    )

    repository.mark_failed(
        DOCUMENT_ID,
        attempt,
        "Partial failure",
    )

    document = start(repository)

    assert document.attempt_count == 2

    assert document.expected_chunks == 0

    assert document.total_pages is None

    assert repository.get_manifest(
        DOCUMENT_ID
    ) is None


def test_retry_event(repository):

    start(repository)

    repository.mark_failed(
        DOCUMENT_ID,
        1,
        "First attempt failed",
    )

    start(repository)

    event = repository.list_events(
        DOCUMENT_ID
    )[-1]

    assert event.details["retry"] is True

    assert event.details["attempt"] == 2

    assert event.previous_status == DocumentStatus.FAILED


@pytest.mark.parametrize(
    "attempt",
    [0, -1, True, "1", None, 2 ** 63],
)
def test_invalid_attempt(repository, attempt):

    start(repository)

    with pytest.raises(
        RegistryStateTransitionError
    ):

        repository.mark_failed(
            DOCUMENT_ID,
            attempt,
            "Failure",
        )


@pytest.mark.parametrize(
    "operation",
    ["manifest", "complete", "fail"],
)
def test_stale_attempt_rejected(
    repository,
    operation,
):

    start(repository)

    repository.mark_failed(
        DOCUMENT_ID,
        1,
        "Attempt one failed",
    )

    start(repository)

    manifest = make_manifest()

    with pytest.raises(
        RegistryStateTransitionError
    ):

        if operation == "manifest":

            repository.save_manifest(
                DOCUMENT_ID,
                1,
                manifest,
            )

        elif operation == "complete":

            repository.mark_indexed(
                DOCUMENT_ID,
                1,
                manifest,
            )

        else:

            repository.mark_failed(
                DOCUMENT_ID,
                1,
                "Stale failure",
            )

    document = repository.require_document(
        DOCUMENT_ID
    )

    assert document.attempt_count == 2

    assert document.status == DocumentStatus.INDEXING


def test_successful_retry(repository):

    start(repository)

    repository.mark_failed(
        DOCUMENT_ID,
        1,
        "First attempt failed",
    )

    document = start(repository)

    manifest = make_manifest()

    repository.save_manifest(
        DOCUMENT_ID,
        document.attempt_count,
        manifest,
    )

    result = repository.mark_indexed(
        DOCUMENT_ID,
        document.attempt_count,
        manifest,
    )

    assert result.is_indexed

    assert result.attempt_count == 2


def test_persistent_completed_lifecycle(
    repository,
    database,
):

    document = complete(repository)

    reopened = DocumentRepository(
        database=RegistryDatabase(
            db_path=database.db_path
        )
    )

    assert reopened.require_document(
        DOCUMENT_ID
    ) == document

    assert reopened.get_manifest(
        DOCUMENT_ID
    ) == make_manifest()

    assert len(
        reopened.list_events(DOCUMENT_ID)
    ) == 4


def test_missing_manifest_entry_detected(
    repository,
    database,
):

    prepare(repository)

    with database.transaction() as connection:

        connection.execute(
            """
            DELETE FROM document_chunks
            WHERE document_id = ?
              AND chunk_index = 1
            """,
            (DOCUMENT_ID,),
        )

    with pytest.raises(
        RegistryRecordError
    ):

        repository.get_manifest(
            DOCUMENT_ID
        )


@pytest.mark.parametrize(
    "operation",
    ["start", "manifest", "complete", "fail"],
)
def test_event_failure_rolls_back_transition(
    repository,
    monkeypatch,
    operation,
):

    if operation == "complete":

        prepare(repository)

    elif operation != "start":

        start(repository)

    before_document = (
        repository.require_document(
            DOCUMENT_ID
        )
    )

    before_manifest = (
        repository.get_manifest(
            DOCUMENT_ID
        )
    )

    before_events = (
        repository.list_events(
            DOCUMENT_ID
        )
    )

    def fail_event(*args, **kwargs):

        raise RuntimeError(
            "Simulated event write failure"
        )

    monkeypatch.setattr(
        repository,
        "_insert_event",
        fail_event,
    )

    with pytest.raises(RuntimeError):

        if operation == "start":

            start(repository)

        elif operation == "manifest":

            repository.save_manifest(
                DOCUMENT_ID,
                1,
                make_manifest(),
            )

        elif operation == "complete":

            repository.mark_indexed(
                DOCUMENT_ID,
                1,
                make_manifest(),
            )

        else:

            repository.mark_failed(
                DOCUMENT_ID,
                1,
                "Simulated failure",
            )

    assert repository.require_document(
        DOCUMENT_ID
    ) == before_document

    assert repository.get_manifest(
        DOCUMENT_ID
    ) == before_manifest

    assert repository.list_events(
        DOCUMENT_ID
    ) == before_events


def test_concurrent_indexing_claim(
    repository,
    database,
):

    workers = 8

    barrier = Barrier(workers)

    def claim(_):

        local = DocumentRepository(
            database=RegistryDatabase(
                db_path=database.db_path
            )
        )

        barrier.wait(timeout=20)

        try:

            local.start_indexing(
                DOCUMENT_ID
            )

            return True

        except RegistryStateTransitionError:

            return False

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        results = list(
            executor.map(
                claim,
                range(workers),
            )
        )

    assert sum(results) == 1

    document = repository.require_document(
        DOCUMENT_ID
    )

    assert document.attempt_count == 1

    assert document.status == DocumentStatus.INDEXING

    assert len(
        repository.list_events(DOCUMENT_ID)
    ) == 2
