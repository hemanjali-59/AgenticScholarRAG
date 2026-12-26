
from datetime import (
    datetime,
    timedelta,
    timezone,
)

from uuid import (
    NAMESPACE_URL,
    uuid4,
    uuid5,
)

import pytest

from pydantic import ValidationError

from backend.registry.models import (
    DocumentStatus,
    DocumentRegistration,
    RegisteredDocument,
    ChunkManifestEntry,
    DocumentManifest,
    DocumentEvent,
    RegistrationResult,
)

DOCUMENT_ID = "a" * 64

CONFIGURATION_HASH = "b" * 64

PAYLOAD_HASH = "c" * 64

NOW = datetime(
    2026,
    12,
    26,
    12,
    0,
    tzinfo=timezone.utc,
)


def registration_data(**updates):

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

    return data


def document_data(**updates):

    data = registration_data()

    data.update({
        "created_at": NOW,
        "updated_at": NOW,
    })

    data.update(updates)

    return data


def indexed_document_data(**updates):

    data = document_data(
        status="indexed",
        total_pages=6,
        expected_chunks=39,
        attempt_count=1,
        indexed_at=NOW,
    )

    data.update(updates)

    return data


def chunk_data(index=0, **updates):

    data = {
        "document_id": DOCUMENT_ID,
        "chunk_id": str(
            uuid5(
                NAMESPACE_URL,
                f"chunk-{index}",
            )
        ),
        "chunk_index": index,
        "page_number": 1,
        "payload_sha256": PAYLOAD_HASH,
    }

    data.update(updates)

    return data


def make_chunk(index=0, **updates):

    return ChunkManifestEntry(
        **chunk_data(index, **updates)
    )


def test_valid_registration():

    registration = DocumentRegistration(
        **registration_data()
    )

    assert (
        registration.document_id
        == DOCUMENT_ID
    )

    assert registration.file_size_bytes == 1024


@pytest.mark.parametrize(
    "field,value",
    [
        ("document_id", "invalid"),
        ("document_id", "z" * 64),
        ("document_id", "A" * 64),
        ("configuration_fingerprint", ""),
        ("configuration_fingerprint", "b" * 63),
        ("filename", ""),
        ("filename", " "),
        ("collection_name", ""),
        ("collection_name", " "),
        ("file_size_bytes", 0),
        ("file_size_bytes", -1),
        ("file_size_bytes", True),
        ("file_size_bytes", "1024"),
    ],
)
def test_invalid_registration(field, value):

    with pytest.raises(ValidationError):

        DocumentRegistration(
            **registration_data(
                **{field: value}
            )
        )


def test_extra_registration_fields_rejected():

    with pytest.raises(ValidationError):

        DocumentRegistration(
            **registration_data(
                unexpected="value"
            )
        )


def test_registration_is_frozen():

    registration = DocumentRegistration(
        **registration_data()
    )

    with pytest.raises(ValidationError):

        registration.filename = "other.pdf"


def test_pending_document():

    document = RegisteredDocument(
        **document_data()
    )

    assert document.status == DocumentStatus.PENDING

    assert document.attempt_count == 0

    assert not document.is_indexed

    assert not document.is_retryable


def test_indexing_document():

    document = RegisteredDocument(
        **document_data(
            status="indexing",
            attempt_count=1,
        )
    )

    assert document.status == DocumentStatus.INDEXING


def test_indexed_document():

    document = RegisteredDocument(
        **indexed_document_data()
    )

    assert document.is_indexed

    assert document.expected_chunks == 39


def test_failed_document():

    document = RegisteredDocument(
        **document_data(
            status="failed",
            attempt_count=1,
            last_error="Simulated failure",
        )
    )

    assert document.is_retryable

    assert not document.is_indexed


@pytest.mark.parametrize(
    "updates",
    [
        {"status": "unknown"},
        {"attempt_count":-1},
        {"expected_chunks":-1},
        {"total_pages": 0},
        {"attempt_count": 1},
        {"last_error": "unexpected error"},
        {"indexed_at": NOW},
        {
            "expected_chunks": 2,
            "total_pages": 1,
        },
        {
            "status": "indexing",
            "attempt_count": 0,
        },
        {
            "status": "indexing",
            "attempt_count": 1,
            "last_error": "old error",
        },
        {
            "status": "indexing",
            "attempt_count": 1,
            "indexed_at": NOW,
        },
        {
            "status": "failed",
            "attempt_count": 1,
        },
        {
            "status": "failed",
            "attempt_count": 1,
            "last_error": " ",
        },
        {
            "status": "failed",
            "attempt_count": 0,
            "last_error": "error",
        },
        {
            "status": "indexing",
            "attempt_count": 1,
            "expected_chunks": 3,
        },
    ],
)
def test_invalid_document_state(updates):

    with pytest.raises(ValidationError):

        RegisteredDocument(
            **document_data(**updates)
        )


@pytest.mark.parametrize(
    "updates",
    [
        {"total_pages": None},
        {"expected_chunks": 0},
        {"attempt_count": 0},
        {"indexed_at": None},
        {"last_error": "unexpected error"},
    ],
)
def test_incomplete_indexed_state(updates):

    with pytest.raises(ValidationError):

        RegisteredDocument(
            **indexed_document_data(
                **updates
            )
        )


def test_naive_timestamp_rejected():

    with pytest.raises(ValidationError):

        RegisteredDocument(
            **document_data(
                created_at=datetime(
                    2026, 12, 26
                )
            )
        )


def test_timestamp_order_rejected():

    with pytest.raises(ValidationError):

        RegisteredDocument(
            **document_data(
                updated_at=(
                    NOW - timedelta(seconds=1)
                )
            )
        )


@pytest.mark.parametrize(
    "indexed_at",
    [
        NOW - timedelta(seconds=1),
        NOW + timedelta(seconds=1),
    ],
)
def test_invalid_indexed_timestamp(indexed_at):

    with pytest.raises(ValidationError):

        RegisteredDocument(
            **indexed_document_data(
                indexed_at=indexed_at
            )
        )


def test_timestamp_normalized_to_utc():

    offset = timezone(
        timedelta(hours=5, minutes=30)
    )

    document = RegisteredDocument(
        **document_data(
            created_at=NOW.astimezone(offset)
        )
    )

    assert document.created_at == NOW

    assert (
        document.created_at.utcoffset()
        == timedelta(0)
    )


def test_valid_chunk():

    chunk = make_chunk()

    assert chunk.chunk_index == 0

    assert chunk.page_number == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("document_id", "invalid"),
        ("chunk_id", "invalid"),
        ("chunk_id", str(uuid4())),
        (
            "chunk_id",
            str(
                uuid5(
                    NAMESPACE_URL,
                    "uppercase",
                )
            ).upper(),
        ),
        ("chunk_index", -1),
        ("chunk_index", True),
        ("page_number", 0),
        ("page_number", -1),
        ("payload_sha256", "invalid"),
    ],
)
def test_invalid_chunk(field, value):

    data = chunk_data()

    data[field] = value

    with pytest.raises(ValidationError):

        ChunkManifestEntry(**data)


def test_valid_manifest():

    manifest = DocumentManifest(
        document_id=DOCUMENT_ID,
        total_pages=2,
        entries=(
            make_chunk(0),
            make_chunk(1, page_number=2),
        ),
    )

    assert manifest.total_chunks == 2

    assert len(manifest.chunk_ids) == 2

    assert isinstance(
        manifest.entries,
        tuple,
    )


def test_empty_manifest_rejected():

    with pytest.raises(ValidationError):

        DocumentManifest(
            document_id=DOCUMENT_ID,
            total_pages=1,
            entries=(),
        )


def test_duplicate_chunk_id_rejected():

    first = make_chunk(0)

    second = make_chunk(
        1,
        chunk_id=first.chunk_id,
    )

    with pytest.raises(ValidationError):

        DocumentManifest(
            document_id=DOCUMENT_ID,
            total_pages=1,
            entries=(first, second),
        )


def test_foreign_document_chunk_rejected():

    with pytest.raises(ValidationError):

        DocumentManifest(
            document_id=DOCUMENT_ID,
            total_pages=1,
            entries=(
                make_chunk(
                    0,
                    document_id="d" * 64,
                ),
            ),
        )


def test_missing_chunk_index_rejected():

    with pytest.raises(ValidationError):

        DocumentManifest(
            document_id=DOCUMENT_ID,
            total_pages=1,
            entries=(
                make_chunk(0),
                make_chunk(2),
            ),
        )


def test_unordered_chunks_rejected():

    with pytest.raises(ValidationError):

        DocumentManifest(
            document_id=DOCUMENT_ID,
            total_pages=1,
            entries=(
                make_chunk(1),
                make_chunk(0),
            ),
        )


def test_out_of_range_page_rejected():

    with pytest.raises(ValidationError):

        DocumentManifest(
            document_id=DOCUMENT_ID,
            total_pages=1,
            entries=(
                make_chunk(
                    0,
                    page_number=2,
                ),
            ),
        )


def test_document_event():

    event = DocumentEvent(
        document_id=DOCUMENT_ID,
        event_type="registered",
        new_status="pending",
        details={"source": "upload"},
    )

    assert (
        event.new_status
        == DocumentStatus.PENDING
    )

    assert event.details == {
        "source": "upload"
    }


def test_event_invalid_status():

    with pytest.raises(ValidationError):

        DocumentEvent(
            document_id=DOCUMENT_ID,
            event_type="registered",
            new_status="unknown",
        )


def test_event_empty_type():

    with pytest.raises(ValidationError):

        DocumentEvent(
            document_id=DOCUMENT_ID,
            event_type=" ",
        )


def test_event_details_isolated():

    first = DocumentEvent(
        document_id=DOCUMENT_ID,
        event_type="first",
    )

    second = DocumentEvent(
        document_id=DOCUMENT_ID,
        event_type="second",
    )

    first.details["example"] = True

    assert second.details == {}


def test_new_registration_result():

    document = RegisteredDocument(
        **document_data()
    )

    result = RegistrationResult(
        document=document,
        created=True,
        configuration_matches=True,
        filename_matches=True,
    )

    assert result.created


@pytest.mark.parametrize(
    "configuration_matches,filename_matches",
    [
        (False, True),
        (True, False),
        (False, False),
    ],
)
def test_invalid_new_registration_result(
    configuration_matches,
    filename_matches,
):

    document = RegisteredDocument(
        **document_data()
    )

    with pytest.raises(ValidationError):

        RegistrationResult(
            document=document,
            created=True,
            configuration_matches=(
                configuration_matches
            ),
            filename_matches=filename_matches,
        )


def test_existing_registration_result():

    document = RegisteredDocument(
        **indexed_document_data()
    )

    result = RegistrationResult(
        document=document,
        created=False,
        configuration_matches=True,
        filename_matches=False,
    )

    assert not result.created

    assert result.document.is_indexed


def test_document_json_roundtrip():

    original = RegisteredDocument(
        **indexed_document_data()
    )

    reconstructed = (
        RegisteredDocument.model_validate_json(
            original.model_dump_json()
        )
    )

    assert reconstructed == original
