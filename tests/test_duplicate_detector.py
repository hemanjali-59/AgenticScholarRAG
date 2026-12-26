
from types import SimpleNamespace

import pytest

from pydantic import ValidationError

from backend.registry.duplicate_models import (
    DuplicateCandidate,
    DuplicateDecision,
)

from backend.registry.duplicate_detector import (
    DuplicateDetector,
)

from backend.registry.exceptions import (
    RegistryIntegrityError,
)

DOCUMENT_ID = "a" * 64

CONFIGURATION_HASH = "b" * 64


@pytest.fixture
def detector():

    return DuplicateDetector()


@pytest.fixture
def candidate():

    return DuplicateCandidate(
        document_id=DOCUMENT_ID,
        filename="sample.pdf",
        file_size_bytes=1024,
        configuration_fingerprint=CONFIGURATION_HASH,
        collection_name="scholar_documents",
    )


def existing_document(**overrides):

    values = {
        "document_id": DOCUMENT_ID,
        "filename": "sample.pdf",
        "file_size_bytes": 1024,
        "configuration_fingerprint": CONFIGURATION_HASH,
        "collection_name": "scholar_documents",
        "status": "pending",
        "attempt_count": 0,
        "expected_chunks": 0,
    }

    values.update(overrides)

    return SimpleNamespace(**values)


def test_new_document(detector, candidate):

    result = detector.classify(candidate)

    assert result.decision == (
        DuplicateDecision.NEW_DOCUMENT
    )

    assert not result.registered

    assert not result.is_duplicate

    assert result.requires_ingestion

    assert not result.safe_to_skip


@pytest.mark.parametrize(
    "status,decision,requires_ingestion",
    [
        (
            "pending",
            DuplicateDecision.PENDING_DOCUMENT,
            True,
        ),
        (
            "indexing",
            DuplicateDecision.INDEXING_IN_PROGRESS,
            False,
        ),
        (
            "failed",
            DuplicateDecision.RETRY_REQUIRED,
            True,
        ),
        (
            "indexed",
            DuplicateDecision.VERIFICATION_REQUIRED,
            False,
        ),
    ],
)
def test_lifecycle_classification(
    detector,
    candidate,
    status,
    decision,
    requires_ingestion,
):

    result = detector.classify(
        candidate,
        existing_document(status=status),
    )

    assert result.decision == decision

    assert result.is_duplicate

    assert result.requires_ingestion == requires_ingestion

    assert result.configuration_matches

    assert result.collection_matches

    assert not result.safe_to_skip


@pytest.mark.parametrize(
    "status",
    [
        "pending",
        "indexing",
        "failed",
        "indexed",
    ],
)
def test_configuration_mismatch_priority(
    detector,
    candidate,
    status,
):

    result = detector.classify(
        candidate,
        existing_document(
            status=status,
            configuration_fingerprint="c" * 64,
        ),
    )

    assert result.decision == (
        DuplicateDecision.CONFIGURATION_MISMATCH
    )

    assert not result.configuration_matches

    assert not result.requires_ingestion

    assert not result.safe_to_skip


def test_collection_mismatch(detector, candidate):

    result = detector.classify(
        candidate,
        existing_document(
            collection_name="other_collection"
        ),
    )

    assert result.decision == (
        DuplicateDecision.CONFIGURATION_MISMATCH
    )

    assert not result.collection_matches


def test_renamed_duplicate(detector, candidate):

    renamed = candidate.model_copy(
        update={"filename": "renamed.pdf"}
    )

    result = detector.classify(
        renamed,
        existing_document(),
    )

    assert result.is_duplicate

    assert result.filename_changed

    assert result.incoming_filename == "renamed.pdf"

    assert result.canonical_filename == "sample.pdf"


def test_indexed_requires_verification(
    detector,
    candidate,
):

    result = detector.classify(
        candidate,
        existing_document(
            status="indexed",
            attempt_count=1,
            expected_chunks=39,
        ),
    )

    assert result.requires_storage_verification

    assert result.expected_chunks == 39

    assert not result.safe_to_skip


def test_attempt_metadata_preserved(
    detector,
    candidate,
):

    result = detector.classify(
        candidate,
        existing_document(
            status="failed",
            attempt_count=3,
            expected_chunks=39,
        ),
    )

    assert result.attempt_count == 3

    assert result.expected_chunks == 39


def test_wrong_document_identity(
    detector,
    candidate,
):

    with pytest.raises(RegistryIntegrityError):

        detector.classify(
            candidate,
            existing_document(
                document_id="d" * 64
            ),
        )


def test_inconsistent_file_size(
    detector,
    candidate,
):

    with pytest.raises(RegistryIntegrityError):

        detector.classify(
            candidate,
            existing_document(
                file_size_bytes=2048
            ),
        )


def test_unknown_registry_status(
    detector,
    candidate,
):

    with pytest.raises(RegistryIntegrityError):

        detector.classify(
            candidate,
            existing_document(
                status="unknown"
            ),
        )


def test_invalid_candidate_type(detector):

    with pytest.raises(TypeError):

        detector.classify("sample.pdf")


@pytest.mark.parametrize(
    "field,value",
    [
        ("document_id", "invalid"),
        ("document_id", "A" * 64),
        ("filename", ""),
        ("filename", "   "),
        ("file_size_bytes", 0),
        ("file_size_bytes", -1),
        ("file_size_bytes", True),
        ("configuration_fingerprint", "invalid"),
        ("collection_name", ""),
        ("collection_name", "   "),
    ],
)
def test_invalid_candidate(
    candidate,
    field,
    value,
):

    data = candidate.model_dump()

    data[field] = value

    with pytest.raises(ValidationError):

        DuplicateCandidate.model_validate(data)


def test_classification_is_deterministic(
    detector,
    candidate,
):

    document = existing_document(
        status="indexed",
        attempt_count=1,
        expected_chunks=39,
    )

    first = detector.classify(
        candidate,
        document,
    )

    second = detector.classify(
        candidate,
        document,
    )

    assert first == second

    assert (
        first.model_dump_json()
        == second.model_dump_json()
    )


def test_classification_does_not_mutate_record(
    detector,
    candidate,
):

    document = existing_document()

    before = vars(document).copy()

    detector.classify(
        candidate,
        document,
    )

    assert vars(document) == before


def test_serialized_decision(detector, candidate):

    result = detector.classify(candidate)

    data = result.model_dump(mode="json")

    assert data["decision"] == "new_document"

    assert data["requires_ingestion"] is True

    assert data["safe_to_skip"] is False
