
from dataclasses import replace
from uuid import NAMESPACE_URL, uuid5

import pytest

from backend.registry.models import (
    DocumentManifest,
    ChunkManifestEntry,
)

from backend.registry.storage_inspector import (
    DocumentStorageInspection,
    InspectedPoint,
)

from backend.registry.manifest_verifier import (
    ManifestVerifier,
)

from backend.registry.exceptions import (
    ManifestVerificationInputError,
    ManifestVerificationIntegrityError,
)

DOCUMENT_ID = "a" * 64

COLLECTION = "scholar_documents"

POINT_A = str(uuid5(NAMESPACE_URL, "point-a"))

POINT_B = str(uuid5(NAMESPACE_URL, "point-b"))

POINT_C = str(uuid5(NAMESPACE_URL, "point-c"))

HASH_A = "b" * 64

HASH_B = "c" * 64


def make_manifest():

    return DocumentManifest(
        document_id=DOCUMENT_ID,
        total_pages=2,
        entries=(
            ChunkManifestEntry(
                document_id=DOCUMENT_ID,
                chunk_id=POINT_A,
                chunk_index=0,
                page_number=1,
                payload_sha256=HASH_A,
            ),
            ChunkManifestEntry(
                document_id=DOCUMENT_ID,
                chunk_id=POINT_B,
                chunk_index=1,
                page_number=2,
                payload_sha256=HASH_B,
            ),
        ),
    )


def make_point(
    point_id=POINT_A,
    payload_hash=HASH_A,
    **overrides,
):

    data = {
        "point_id": point_id,
        "payload_sha256": payload_hash,
        "payload_valid": True,
        "vector_valid": True,
        "vector_dimensions": 384,
        "vector_norm": 1.0,
    }

    data.update(overrides)

    return InspectedPoint(**data)


def make_inspection(
    points=None,
    **overrides,
):

    if points is None:

        points = (
            make_point(),
            make_point(
                POINT_B,
                HASH_B,
            ),
        )

    data = {
        "document_id": DOCUMENT_ID,
        "collection_name": COLLECTION,
        "count_before": len(points),
        "count_after": len(points),
        "points": tuple(points),
        "scroll_requests": 1,
        "collection_validation_ms": 1.0,
        "storage_inspection_ms": 2.0,
        "total_ms": 3.0,
    }

    data.update(overrides)

    return DocumentStorageInspection(**data)


@pytest.fixture
def verifier():

    return ManifestVerifier()


def verify(
    verifier,
    inspection=None,
    manifest=None,
    collection=COLLECTION,
):

    return verifier.verify(
        manifest=(
            manifest
            if manifest is not None
            else make_manifest()
        ),
        inspection=(
            inspection
            if inspection is not None
            else make_inspection()
        ),
        expected_collection_name=collection,
    )


def test_consistent_manifest(verifier):

    result = verify(verifier)

    assert result.is_consistent

    assert result.expected_count == 2

    assert result.actual_count == 2

    assert result.matching_point_count == 2


def test_missing_point(verifier):

    result = verify(
        verifier,
        make_inspection(
            [make_point()]
        ),
    )

    assert result.missing_point_ids == (
        POINT_B,
    )

    assert not result.is_consistent


def test_all_points_missing(verifier):

    result = verify(
        verifier,
        make_inspection([]),
    )

    assert result.actual_count == 0

    assert set(result.missing_point_ids) == {
        POINT_A,
        POINT_B,
    }

    assert not result.is_consistent


def test_unexpected_point(verifier):

    result = verify(
        verifier,
        make_inspection([
            make_point(),
            make_point(POINT_B, HASH_B),
            make_point(POINT_C),
        ]),
    )

    assert result.unexpected_point_ids == (
        POINT_C,
    )

    assert not result.is_consistent


def test_equal_count_different_ids(verifier):

    result = verify(
        verifier,
        make_inspection([
            make_point(),
            make_point(POINT_C),
        ]),
    )

    assert result.expected_count == (
        result.actual_count
    )

    assert result.missing_point_ids == (
        POINT_B,
    )

    assert result.unexpected_point_ids == (
        POINT_C,
    )

    assert not result.is_consistent


def test_payload_hash_mismatch(verifier):

    result = verify(
        verifier,
        make_inspection([
            make_point(
                payload_hash="d" * 64
            ),
            make_point(POINT_B, HASH_B),
        ]),
    )

    assert result.payload_mismatch_ids == (
        POINT_A,
    )

    assert not result.is_consistent


def test_invalid_payload_with_matching_hash(
    verifier,
):

    result = verify(
        verifier,
        make_inspection([
            make_point(
                payload_valid=False
            ),
            make_point(POINT_B, HASH_B),
        ]),
    )

    assert result.payload_mismatch_ids == (
        POINT_A,
    )


def test_missing_payload_hash(verifier):

    result = verify(
        verifier,
        make_inspection([
            make_point(
                payload_hash=None,
                payload_valid=False,
            ),
            make_point(POINT_B, HASH_B),
        ]),
    )

    assert result.payload_mismatch_ids == (
        POINT_A,
    )


def test_invalid_vector(verifier):

    result = verify(
        verifier,
        make_inspection([
            make_point(
                vector_valid=False
            ),
            make_point(POINT_B, HASH_B),
        ]),
    )

    assert result.invalid_vector_ids == (
        POINT_A,
    )

    assert not result.is_consistent


def test_unexpected_invalid_vector(verifier):

    result = verify(
        verifier,
        make_inspection([
            make_point(),
            make_point(POINT_B, HASH_B),
            make_point(
                POINT_C,
                vector_valid=False,
            ),
        ]),
    )

    assert result.invalid_vector_ids == (
        POINT_C,
    )

    assert result.unexpected_point_ids == (
        POINT_C,
    )


def test_multiple_inconsistencies(verifier):

    result = verify(
        verifier,
        make_inspection([
            make_point(
                payload_hash="d" * 64
            ),
            make_point(
                POINT_C,
                vector_valid=False,
            ),
        ]),
    )

    assert result.missing_point_ids == (
        POINT_B,
    )

    assert result.unexpected_point_ids == (
        POINT_C,
    )

    assert result.payload_mismatch_ids == (
        POINT_A,
    )

    assert result.invalid_vector_ids == (
        POINT_C,
    )

    assert not result.is_consistent


def test_point_order_independent(verifier):

    first = verify(verifier)

    second = verify(
        verifier,
        make_inspection([
            make_point(POINT_B, HASH_B),
            make_point(),
        ]),
    )

    assert first == second


def test_document_identity_mismatch(verifier):

    with pytest.raises(
        ManifestVerificationIntegrityError,
        match="identities",
    ):

        verify(
            verifier,
            make_inspection(
                document_id="d" * 64
            ),
        )


def test_collection_mismatch(verifier):

    with pytest.raises(
        ManifestVerificationIntegrityError,
        match="collection",
    ):

        verify(
            verifier,
            make_inspection(
                collection_name="other_collection"
            ),
        )


@pytest.mark.parametrize(
    "collection",
    ["", " ", None, 123],
)
def test_invalid_expected_collection(
    verifier,
    collection,
):

    with pytest.raises(
        ManifestVerificationInputError
    ):

        verify(
            verifier,
            collection=collection,
        )


@pytest.mark.parametrize(
    "manifest",
    [None, {}, "invalid", 123],
)
def test_invalid_manifest_type(
    verifier,
    manifest,
):

    with pytest.raises(
        ManifestVerificationInputError
    ):

        verifier.verify(
            manifest,
            make_inspection(),
            COLLECTION,
        )


@pytest.mark.parametrize(
    "inspection",
    [None, {}, "invalid", 123],
)
def test_invalid_inspection_type(
    verifier,
    inspection,
):

    with pytest.raises(
        ManifestVerificationInputError
    ):

        verifier.verify(
            make_manifest(),
            inspection,
            COLLECTION,
        )


def test_invalid_manifest_copy(verifier):

    manifest = make_manifest().model_copy(
        update={"entries": ()}
    )

    with pytest.raises(
        ManifestVerificationInputError
    ):

        verify(
            verifier,
            manifest=manifest,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"count_before": 3},
        {"count_after": 3},
        {"count_before":-1},
        {"count_after": True},
        {"document_id": "invalid"},
        {"collection_name": ""},
    ],
)
def test_invalid_inspection_evidence(
    verifier,
    overrides,
):

    with pytest.raises(
        ManifestVerificationIntegrityError
    ):

        verify(
            verifier,
            make_inspection(**overrides),
        )


def test_duplicate_point_ids(verifier):

    with pytest.raises(
        ManifestVerificationIntegrityError
    ):

        verify(
            verifier,
            make_inspection([
                make_point(),
                make_point(),
            ]),
        )


def test_invalid_point_uuid(verifier):

    with pytest.raises(
        ManifestVerificationIntegrityError
    ):

        verify(
            verifier,
            make_inspection([
                make_point("invalid"),
            ]),
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"payload_sha256": "invalid"},
        {"payload_sha256": None},
        {"payload_valid": "true"},
        {"vector_valid": 1},
        {"vector_dimensions": 0},
        {"vector_norm": None},
        {"vector_norm": float("nan")},
        {"vector_norm": float("inf")},
        {"vector_norm": 2.0},
    ],
)
def test_invalid_point_evidence(
    verifier,
    overrides,
):

    point = replace(
        make_point(),
        **overrides,
    )

    with pytest.raises(
        ManifestVerificationIntegrityError
    ):

        verify(
            verifier,
            make_inspection([point]),
        )


def test_inputs_not_modified(verifier):

    manifest = make_manifest()

    inspection = make_inspection()

    before = manifest.model_dump_json()

    verify(
        verifier,
        inspection,
        manifest,
    )

    assert manifest.model_dump_json() == before

    assert inspection == make_inspection()


def test_deterministic_serialization(verifier):

    first = verify(verifier)

    second = verify(verifier)

    assert (
        first.model_dump_json()
        == second.model_dump_json()
    )


def test_verification_flags_with_mismatch(
    verifier,
):

    result = verify(
        verifier,
        make_inspection([
            make_point(
                payload_hash="d" * 64
            ),
            make_point(POINT_B, HASH_B),
        ]),
    )

    assert result.payloads_verified

    assert result.vectors_verified

    assert result.inspection_complete

    assert not result.is_consistent
