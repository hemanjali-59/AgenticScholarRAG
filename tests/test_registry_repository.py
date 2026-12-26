
import sqlite3

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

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
)

from backend.registry.exceptions import (
    RegistryRepositoryError,
    RegistryDocumentNotFoundError,
    RegistryRecordError,
    RegistryTransactionError,
)

DOCUMENT_ID = "a" * 64

CONFIGURATION_HASH = "b" * 64


@pytest.fixture
def database(tmp_path):

    db = RegistryDatabase(
        db_path=tmp_path / "registry.sqlite3"
    )

    RegistryMigrationManager(
        database=db
    ).migrate()

    return db


@pytest.fixture
def repository(database):

    return DocumentRepository(
        database=database
    )


def make_registration(**updates):

    data = {
        "document_id": DOCUMENT_ID,
        "filename": "sample.pdf",
        "file_size_bytes": 1024,
        "configuration_fingerprint": (
            CONFIGURATION_HASH
        ),
        "collection_name": (
            "scholar_documents"
        ),
    }

    data.update(updates)

    return DocumentRegistration(**data)


def test_empty_repository(repository):

    assert repository.count_documents() == 0

    assert repository.list_documents() == []


def test_register_document(repository):

    result = repository.register(
        make_registration()
    )

    assert result.created

    assert result.configuration_matches

    assert result.filename_matches

    assert (
        result.document.status
        == DocumentStatus.PENDING
    )

    assert result.document.attempt_count == 0

    assert result.document.expected_chunks == 0

    assert repository.count_documents() == 1


def test_registration_event(repository):

    result = repository.register(
        make_registration()
    )

    events = repository.list_events(
        DOCUMENT_ID
    )

    assert len(events) == 1

    event = events[0]

    assert event.event_type == "registered"

    assert event.previous_status is None

    assert event.new_status == DocumentStatus.PENDING

    assert event.event_id is not None

    assert (
        event.created_at
        == result.document.created_at
    )

    assert (
        event.details["filename"]
        == "sample.pdf"
    )

    assert (
        event.details["configuration_fingerprint"]
        == CONFIGURATION_HASH
    )


def test_idempotent_registration(repository):

    registration = make_registration()

    first = repository.register(
        registration
    )

    second = repository.register(
        registration
    )

    assert first.created

    assert not second.created

    assert second.configuration_matches

    assert second.filename_matches

    assert first.document == second.document

    assert repository.count_documents() == 1

    assert len(
        repository.list_events(DOCUMENT_ID)
    ) == 1


def test_renamed_document(repository):

    first = repository.register(
        make_registration()
    )

    second = repository.register(
        make_registration(
            filename="renamed.pdf"
        )
    )

    assert not second.created

    assert second.configuration_matches

    assert not second.filename_matches

    assert (
        second.document.filename
        == "sample.pdf"
    )

    assert second.document == first.document


def test_configuration_mismatch(repository):

    first = repository.register(
        make_registration()
    )

    second = repository.register(
        make_registration(
            configuration_fingerprint="c" * 64
        )
    )

    assert not second.created

    assert not second.configuration_matches

    assert second.filename_matches

    assert first.document == second.document


def test_collection_mismatch(repository):

    repository.register(
        make_registration()
    )

    result = repository.register(
        make_registration(
            collection_name="other_collection"
        )
    )

    assert not result.configuration_matches

    assert not result.created


def test_inconsistent_file_size(repository):

    repository.register(
        make_registration()
    )

    with pytest.raises(RegistryRecordError):

        repository.register(
            make_registration(
                file_size_bytes=2048
            )
        )

    assert repository.count_documents() == 1


def test_get_document(repository):

    registered = repository.register(
        make_registration()
    )

    document = repository.get_document(
        DOCUMENT_ID
    )

    assert document == registered.document


def test_missing_document(repository):

    assert (
        repository.get_document(DOCUMENT_ID)
        is None
    )


def test_require_document(repository):

    registered = repository.register(
        make_registration()
    )

    assert (
        repository.require_document(DOCUMENT_ID)
        == registered.document
    )


def test_require_missing_document(repository):

    with pytest.raises(
        RegistryDocumentNotFoundError
    ):

        repository.require_document(
            DOCUMENT_ID
        )


def test_document_exists(repository):

    assert not repository.document_exists(
        DOCUMENT_ID
    )

    repository.register(
        make_registration()
    )

    assert repository.document_exists(
        DOCUMENT_ID
    )


@pytest.mark.parametrize(
    "document_id",
    [
        "",
        "invalid",
        "z" * 64,
        "A" * 64,
        None,
    ],
)
def test_invalid_document_id(
    repository,
    document_id,
):

    with pytest.raises(
        RegistryRepositoryError
    ):

        repository.get_document(
            document_id
        )


def test_invalid_registration_type(repository):

    with pytest.raises(
        RegistryRepositoryError
    ):

        repository.register({})


def test_constructed_invalid_registration(
    repository,
):

    registration = make_registration().model_copy(
        update={"file_size_bytes":-1}
    )

    with pytest.raises(
        RegistryRepositoryError
    ):

        repository.register(registration)


def test_multiple_documents(repository):

    for character in ["a", "b", "c"]:

        repository.register(
            make_registration(
                document_id=character * 64
            )
        )

    assert repository.count_documents() == 3

    assert len(
        repository.list_documents()
    ) == 3


def test_status_filter(repository):

    repository.register(
        make_registration()
    )

    assert repository.count_documents(
        DocumentStatus.PENDING
    ) == 1

    assert repository.count_documents(
        DocumentStatus.INDEXED
    ) == 0

    assert len(
        repository.list_documents(
            status="pending"
        )
    ) == 1

    assert repository.list_documents(
        status="failed"
    ) == []


@pytest.mark.parametrize(
    "status",
    [
        "unknown",
        "",
        123,
    ],
)
def test_invalid_status(repository, status):

    with pytest.raises(
        RegistryRepositoryError
    ):

        repository.list_documents(
            status=status
        )


def test_pagination(repository):

    for character in ["a", "b", "c", "d", "e"]:

        repository.register(
            make_registration(
                document_id=character * 64
            )
        )

    complete = repository.list_documents()

    first = repository.list_documents(
        limit=2,
        offset=0,
    )

    second = repository.list_documents(
        limit=2,
        offset=2,
    )

    third = repository.list_documents(
        limit=2,
        offset=4,
    )

    assert first + second + third == complete


@pytest.mark.parametrize(
    "limit,offset",
    [
        (0, 0),
        (-1, 0),
        (1001, 0),
        (True, 0),
        ("10", 0),
        (10, -1),
        (10, True),
        (10, 2 ** 63),
    ],
)
def test_invalid_pagination(
    repository,
    limit,
    offset,
):

    with pytest.raises(
        RegistryRepositoryError
    ):

        repository.list_documents(
            limit=limit,
            offset=offset,
        )


def test_event_pagination(repository):

    repository.register(
        make_registration()
    )

    assert len(
        repository.list_events(
            DOCUMENT_ID,
            limit=1,
        )
    ) == 1

    assert repository.list_events(
        DOCUMENT_ID,
        offset=1,
    ) == []


def test_events_for_missing_document(repository):

    with pytest.raises(
        RegistryDocumentNotFoundError
    ):

        repository.list_events(
            DOCUMENT_ID
        )


def test_sql_injection_like_filename(repository):

    filename = "x'); DROP TABLE documents; --.pdf"

    result = repository.register(
        make_registration(
            filename=filename
        )
    )

    assert result.document.filename == filename

    assert repository.count_documents() == 1


def test_persistent_registration(
    repository,
    database,
):

    result = repository.register(
        make_registration()
    )

    reopened = DocumentRepository(
        database=RegistryDatabase(
            db_path=database.db_path
        )
    )

    assert (
        reopened.require_document(DOCUMENT_ID)
        == result.document
    )

    assert len(
        reopened.list_events(DOCUMENT_ID)
    ) == 1


def test_event_failure_rolls_back_registration(
    repository,
    database,
    monkeypatch,
):

    def fail_event(*args, **kwargs):

        raise RuntimeError(
            "Simulated event failure"
        )

    monkeypatch.setattr(
        repository,
        "_insert_event",
        fail_event,
    )

    with pytest.raises(RuntimeError):

        repository.register(
            make_registration()
        )

    assert repository.count_documents() == 0

    with database.connection() as connection:

        count = connection.execute(
            "SELECT COUNT(*) FROM document_events"
        ).fetchone()[0]

    assert count == 0


def test_sql_event_failure_rolls_back_registration(
    repository,
    database,
    monkeypatch,
):

    def fail_event(*args, **kwargs):

        raise sqlite3.IntegrityError(
            "Simulated database constraint failure"
        )

    monkeypatch.setattr(
        repository,
        "_insert_event",
        fail_event,
    )

    with pytest.raises(
        RegistryTransactionError
    ):

        repository.register(
            make_registration()
        )

    assert repository.count_documents() == 0


def test_invalid_stored_record(
    repository,
    database,
):

    repository.register(
        make_registration()
    )

    # Deliberately create a state allowed by the
    # current SQL schema but rejected by our models.

    with database.transaction() as connection:

        connection.execute(
            """
            UPDATE documents
            SET attempt_count = 1
            WHERE document_id = ?
            """,
            (DOCUMENT_ID,),
        )

    with pytest.raises(RegistryRecordError):

        repository.get_document(
            DOCUMENT_ID
        )


def test_concurrent_duplicate_registration(
    repository,
    database,
):

    workers = 8

    barrier = Barrier(workers)

    def register_document(_):

        local_repository = DocumentRepository(
            database=RegistryDatabase(
                db_path=database.db_path
            )
        )

        barrier.wait(timeout=20)

        return local_repository.register(
            make_registration()
        )

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        results = list(
            executor.map(
                register_document,
                range(workers),
            )
        )

    assert sum(
        result.created
        for result in results
    ) == 1

    assert all(
        result.configuration_matches
        for result in results
    )

    assert repository.count_documents() == 1

    assert len(
        repository.list_events(DOCUMENT_ID)
    ) == 1


def test_concurrent_distinct_documents(
    repository,
    database,
):

    workers = 8

    barrier = Barrier(workers)

    def register_document(index):

        local_repository = DocumentRepository(
            database=RegistryDatabase(
                db_path=database.db_path
            )
        )

        barrier.wait(timeout=20)

        return local_repository.register(
            make_registration(
                document_id=f"{index:064x}"
            )
        )

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        results = list(
            executor.map(
                register_document,
                range(workers),
            )
        )

    assert all(
        result.created
        for result in results
    )

    assert repository.count_documents() == workers

    with database.connection() as connection:

        count = connection.execute(
            "SELECT COUNT(*) FROM document_events"
        ).fetchone()[0]

    assert count == workers
