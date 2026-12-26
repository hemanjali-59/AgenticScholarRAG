
import subprocess
import sys

from pathlib import Path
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
    RegistryStateTransitionError,
)

DOCUMENT_ID = "a" * 64

CONFIGURATION_HASH = "b" * 64

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


@pytest.fixture
def database(tmp_path):

    db = RegistryDatabase(
        db_path=tmp_path / "recovery.sqlite3"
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


def make_manifest():

    return DocumentManifest(
        document_id=DOCUMENT_ID,
        total_pages=3,
        entries=tuple(
            ChunkManifestEntry(
                document_id=DOCUMENT_ID,
                chunk_id=str(
                    uuid5(
                        NAMESPACE_URL,
                        f"recovery-{index}",
                    )
                ),
                chunk_index=index,
                page_number=index + 1,
                payload_sha256="c" * 64,
            )
            for index in range(3)
        ),
    )


CHILD_SETUP = """
import os
import sys

from backend.registry.database import (
    RegistryDatabase,
)

from backend.registry.repository import (
    DocumentRepository,
)

from backend.registry.models import (
    DocumentManifest,
)

database = RegistryDatabase(
    db_path=sys.argv[1]
)

repository = DocumentRepository(
    database=database
)

document_id = sys.argv[2]

manifest = DocumentManifest.model_validate_json(
    sys.argv[3]
)
"""


def run_child(database, operation):

    child_script = CHILD_SETUP + chr(10) + operation

    compile(
        child_script,
        "<registry-recovery-child>",
        "exec",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            child_script,
            str(database.db_path),
            DOCUMENT_ID,
            make_manifest().model_dump_json(),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 73, (
        f"Unexpected child exit code: {result.returncode}"
        +chr(10)
        +f"STDOUT: {result.stdout}"
        +chr(10)
        +f"STDERR: {result.stderr}"
    )


def reopen(database):

    return DocumentRepository(
        database=RegistryDatabase(
            db_path=database.db_path
        )
    )


def assert_integrity(database):

    assert database.integrity_check()

    with database.connection() as connection:

        violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

    assert violations == []


def test_interrupted_uncommitted_transaction(
    repository,
    database,
):

    before = repository.require_document(
        DOCUMENT_ID
    )

    run_child(
        database,
        """
with database.transaction() as connection:

    connection.execute(
        '''
        UPDATE documents
        SET status = 'indexing',
            attempt_count = 1
        WHERE document_id = ?
        ''',
        (document_id,),
    )

    os._exit(73)
""",
    )

    recovered = reopen(database)

    assert recovered.require_document(
        DOCUMENT_ID
    ) == before

    assert len(
        recovered.list_events(DOCUMENT_ID)
    ) == 1

    assert_integrity(database)


def test_committed_indexing_claim_survives(
    repository,
    database,
):

    run_child(
        database,
        """
repository.start_indexing(document_id)

os._exit(73)
""",
    )

    recovered = reopen(database)

    document = recovered.require_document(
        DOCUMENT_ID
    )

    assert document.status == DocumentStatus.INDEXING

    assert document.attempt_count == 1

    assert recovered.get_manifest(
        DOCUMENT_ID
    ) is None

    assert len(
        recovered.list_events(DOCUMENT_ID)
    ) == 2

    assert_integrity(database)


def test_interrupted_manifest_transaction(
    repository,
    database,
):

    repository.start_indexing(
        DOCUMENT_ID
    )

    before = repository.require_document(
        DOCUMENT_ID
    )

    run_child(
        database,
        """
def terminate_before_event(*args, **kwargs):

    os._exit(73)

repository._insert_event = terminate_before_event

repository.save_manifest(
    document_id,
    1,
    manifest,
)
""",
    )

    recovered = reopen(database)

    assert recovered.require_document(
        DOCUMENT_ID
    ) == before

    assert recovered.get_manifest(
        DOCUMENT_ID
    ) is None

    assert len(
        recovered.list_events(DOCUMENT_ID)
    ) == 2

    assert_integrity(database)


def test_committed_manifest_survives(
    repository,
    database,
):

    repository.start_indexing(
        DOCUMENT_ID
    )

    run_child(
        database,
        """
repository.save_manifest(
    document_id,
    1,
    manifest,
)

os._exit(73)
""",
    )

    recovered = reopen(database)

    document = recovered.require_document(
        DOCUMENT_ID
    )

    assert document.status == DocumentStatus.INDEXING

    assert document.expected_chunks == 3

    assert recovered.get_manifest(
        DOCUMENT_ID
    ) == make_manifest()

    assert len(
        recovered.list_events(DOCUMENT_ID)
    ) == 3

    assert_integrity(database)


def test_interrupted_completion_transaction(
    repository,
    database,
):

    repository.start_indexing(
        DOCUMENT_ID
    )

    repository.save_manifest(
        DOCUMENT_ID,
        1,
        make_manifest(),
    )

    before = repository.require_document(
        DOCUMENT_ID
    )

    run_child(
        database,
        """
def terminate_before_event(*args, **kwargs):

    os._exit(73)

repository._insert_event = terminate_before_event

repository.mark_indexed(
    document_id,
    1,
    manifest,
)
""",
    )

    recovered = reopen(database)

    assert recovered.require_document(
        DOCUMENT_ID
    ) == before

    assert recovered.get_manifest(
        DOCUMENT_ID
    ) == make_manifest()

    assert len(
        recovered.list_events(DOCUMENT_ID)
    ) == 3

    assert_integrity(database)


def test_committed_completion_survives(
    repository,
    database,
):

    repository.start_indexing(
        DOCUMENT_ID
    )

    repository.save_manifest(
        DOCUMENT_ID,
        1,
        make_manifest(),
    )

    run_child(
        database,
        """
repository.mark_indexed(
    document_id,
    1,
    manifest,
)

os._exit(73)
""",
    )

    recovered = reopen(database)

    document = recovered.require_document(
        DOCUMENT_ID
    )

    assert document.is_indexed

    assert document.indexed_at is not None

    assert recovered.get_manifest(
        DOCUMENT_ID
    ) == make_manifest()

    assert len(
        recovered.list_events(DOCUMENT_ID)
    ) == 4

    assert_integrity(database)


def test_interrupted_failure_transaction(
    repository,
    database,
):

    repository.start_indexing(
        DOCUMENT_ID
    )

    before = repository.require_document(
        DOCUMENT_ID
    )

    run_child(
        database,
        """
def terminate_before_event(*args, **kwargs):

    os._exit(73)

repository._insert_event = terminate_before_event

repository.mark_failed(
    document_id,
    1,
    "Simulated failure",
)
""",
    )

    recovered = reopen(database)

    assert recovered.require_document(
        DOCUMENT_ID
    ) == before

    assert len(
        recovered.list_events(DOCUMENT_ID)
    ) == 2

    assert_integrity(database)


def test_committed_failure_survives(
    repository,
    database,
):

    repository.start_indexing(
        DOCUMENT_ID
    )

    repository.save_manifest(
        DOCUMENT_ID,
        1,
        make_manifest(),
    )

    run_child(
        database,
        """
repository.mark_failed(
    document_id,
    1,
    "Simulated failure",
)

os._exit(73)
""",
    )

    recovered = reopen(database)

    document = recovered.require_document(
        DOCUMENT_ID
    )

    assert document.status == DocumentStatus.FAILED

    assert document.last_error == (
        "Simulated failure"
    )

    assert recovered.get_manifest(
        DOCUMENT_ID
    ) == make_manifest()

    assert len(
        recovered.list_events(DOCUMENT_ID)
    ) == 4

    assert_integrity(database)


def test_interrupted_retry_preserves_old_manifest(
    repository,
    database,
):

    repository.start_indexing(
        DOCUMENT_ID
    )

    repository.save_manifest(
        DOCUMENT_ID,
        1,
        make_manifest(),
    )

    repository.mark_failed(
        DOCUMENT_ID,
        1,
        "First attempt failed",
    )

    before = repository.require_document(
        DOCUMENT_ID
    )

    run_child(
        database,
        """
def terminate_before_event(*args, **kwargs):

    os._exit(73)

repository._insert_event = terminate_before_event

repository.start_indexing(document_id)
""",
    )

    recovered = reopen(database)

    assert recovered.require_document(
        DOCUMENT_ID
    ) == before

    assert recovered.get_manifest(
        DOCUMENT_ID
    ) == make_manifest()

    assert len(
        recovered.list_events(DOCUMENT_ID)
    ) == 4

    assert_integrity(database)


def test_committed_retry_survives(
    repository,
    database,
):

    repository.start_indexing(
        DOCUMENT_ID
    )

    repository.save_manifest(
        DOCUMENT_ID,
        1,
        make_manifest(),
    )

    repository.mark_failed(
        DOCUMENT_ID,
        1,
        "First attempt failed",
    )

    run_child(
        database,
        """
repository.start_indexing(document_id)

os._exit(73)
""",
    )

    recovered = reopen(database)

    document = recovered.require_document(
        DOCUMENT_ID
    )

    assert document.status == DocumentStatus.INDEXING

    assert document.attempt_count == 2

    assert document.expected_chunks == 0

    assert document.last_error is None

    assert recovered.get_manifest(
        DOCUMENT_ID
    ) is None

    assert len(
        recovered.list_events(DOCUMENT_ID)
    ) == 5

    assert_integrity(database)


def test_interrupted_worker_not_automatically_reclaimed(
    repository,
    database,
):

    run_child(
        database,
        """
repository.start_indexing(document_id)

os._exit(73)
""",
    )

    recovered = reopen(database)

    with pytest.raises(
        RegistryStateTransitionError
    ):

        recovered.start_indexing(
            DOCUMENT_ID
        )

    document = recovered.require_document(
        DOCUMENT_ID
    )

    assert document.attempt_count == 1

    assert document.status == DocumentStatus.INDEXING

    assert_integrity(database)
