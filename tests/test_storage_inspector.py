
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import NAMESPACE_URL, uuid5

import pytest

from backend.registry.configuration import (
    sha256_json,
)

from backend.registry.storage_inspector import (
    QdrantStorageInspector,
)

from backend.registry.exceptions import (
    StorageInspectionInputError,
    StorageInspectionUnavailableError,
    StorageInspectionIntegrityError,
    StorageInspectionLimitError,
)

DOCUMENT_ID = "a" * 64

POINT_A = str(uuid5(NAMESPACE_URL, "point-a"))

POINT_B = str(uuid5(NAMESPACE_URL, "point-b"))

POINT_C = str(uuid5(NAMESPACE_URL, "point-c"))


def make_vector():

    return [1.0] + [0.0] * 383


def make_point(point_id=POINT_A):

    return SimpleNamespace(
        id=point_id,
        payload={
            "document_id": DOCUMENT_ID,
            "chunk_id": point_id,
            "text": "Research content.",
        },
        vector=make_vector(),
    )


def count_response(count):

    return SimpleNamespace(
        count=count
    )


@pytest.fixture
def qdrant_service():

    service = Mock()

    service.collection_name = (
        "scholar_documents"
    )

    service.dimensions = 384

    return service


@pytest.fixture
def inspector(qdrant_service):

    return QdrantStorageInspector(
        qdrant_service=qdrant_service
    )


def configure_storage(
    service,
    points,
):

    service.client.count.return_value = (
        count_response(len(points))
    )

    service.client.scroll.return_value = (
        points,
        None,
    )


def test_empty_document(
    inspector,
    qdrant_service,
):

    configure_storage(
        qdrant_service,
        [],
    )

    result = inspector.inspect_document(
        DOCUMENT_ID
    )

    assert result.actual_count == 0

    assert result.inspection_complete

    assert result.point_ids == ()


def test_single_point(
    inspector,
    qdrant_service,
):

    configure_storage(
        qdrant_service,
        [make_point()],
    )

    result = inspector.inspect_document(
        DOCUMENT_ID
    )

    assert result.actual_count == 1

    assert result.inspection_complete

    assert result.point_ids == (POINT_A,)

    assert result.points[0].vector_valid

    assert result.points[0].payload_valid


def test_multiple_points(
    inspector,
    qdrant_service,
):

    configure_storage(
        qdrant_service,
        [
            make_point(POINT_A),
            make_point(POINT_B),
        ],
    )

    result = inspector.inspect_document(
        DOCUMENT_ID
    )

    assert result.actual_count == 2

    assert set(result.point_ids) == {
        POINT_A,
        POINT_B,
    }


def test_paginated_inspection(
    inspector,
    qdrant_service,
):

    qdrant_service.client.count.return_value = (
        count_response(3)
    )

    qdrant_service.client.scroll.side_effect = [
        ([make_point(POINT_A)], POINT_B),
        ([make_point(POINT_B)], POINT_C),
        ([make_point(POINT_C)], None),
    ]

    result = inspector.inspect_document(
        DOCUMENT_ID
    )

    assert result.actual_count == 3

    assert result.scroll_requests == 3

    assert result.inspection_complete


def test_payload_hash(
    inspector,
    qdrant_service,
):

    point = make_point()

    configure_storage(
        qdrant_service,
        [point],
    )

    result = inspector.inspect_document(
        DOCUMENT_ID
    )

    assert result.points[0].payload_sha256 == (
        sha256_json(point.payload)
    )


def test_deterministic_point_order(
    inspector,
    qdrant_service,
):

    configure_storage(
        qdrant_service,
        [
            make_point(POINT_B),
            make_point(POINT_A),
        ],
    )

    result = inspector.inspect_document(
        DOCUMENT_ID
    )

    assert result.point_ids == tuple(
        sorted([POINT_A, POINT_B])
    )


@pytest.mark.parametrize(
    "document_id",
    [
        "",
        "invalid",
        "A" * 64,
        None,
    ],
)
def test_invalid_document_id(
    inspector,
    document_id,
):

    with pytest.raises(
        StorageInspectionInputError
    ):

        inspector.inspect_document(
            document_id
        )


@pytest.mark.parametrize(
    "page_size",
    [0, -1, 1001, True, 1.5],
)
def test_invalid_page_size(
    qdrant_service,
    page_size,
):

    with pytest.raises(
        StorageInspectionInputError
    ):

        QdrantStorageInspector(
            qdrant_service=qdrant_service,
            page_size=page_size,
        )


@pytest.mark.parametrize(
    "max_points",
    [0, -1, True, 1.5],
)
def test_invalid_max_points(
    qdrant_service,
    max_points,
):

    with pytest.raises(
        StorageInspectionInputError
    ):

        QdrantStorageInspector(
            qdrant_service=qdrant_service,
            max_points=max_points,
        )


@pytest.mark.parametrize(
    "tolerance",
    [
        0,
        -1,
        1,
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_invalid_tolerance(
    qdrant_service,
    tolerance,
):

    with pytest.raises(
        StorageInspectionInputError
    ):

        QdrantStorageInspector(
            qdrant_service=qdrant_service,
            norm_tolerance=tolerance,
        )


@pytest.mark.parametrize(
    "point_id",
    [
        123,
        "",
        "invalid",
        POINT_A.upper(),
        "550e8400-e29b-41d4-a716-446655440000",
    ],
)
def test_invalid_point_identity(
    inspector,
    qdrant_service,
    point_id,
):

    configure_storage(
        qdrant_service,
        [make_point(point_id)],
    )

    with pytest.raises(
        StorageInspectionIntegrityError
    ):

        inspector.inspect_document(
            DOCUMENT_ID
        )


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"document_id": "b" * 64},
        {
            "document_id": DOCUMENT_ID,
            "chunk_id": POINT_B,
        },
        {
            "document_id": DOCUMENT_ID,
            "chunk_id": POINT_A,
            "invalid": float("nan"),
        },
    ],
)
def test_invalid_payload(
    inspector,
    qdrant_service,
    payload,
):

    point = make_point()

    point.payload = payload

    configure_storage(
        qdrant_service,
        [point],
    )

    result = inspector.inspect_document(
        DOCUMENT_ID
    )

    assert result.invalid_payload_ids == (
        POINT_A,
    )


@pytest.mark.parametrize(
    "vector",
    [
        None,
        {},
        [],
        [1.0],
        [0.0] * 384,
        [2.0] + [0.0] * 383,
        [float("nan")] + [0.0] * 383,
        [float("inf")] + [0.0] * 383,
        ["1.0"] + [0.0] * 383,
        [True] + [0.0] * 383,
    ],
)
def test_invalid_vector(
    inspector,
    qdrant_service,
    vector,
):

    point = make_point()

    point.vector = vector

    configure_storage(
        qdrant_service,
        [point],
    )

    result = inspector.inspect_document(
        DOCUMENT_ID
    )

    assert result.invalid_vector_ids == (
        POINT_A,
    )


def test_duplicate_point_response(
    inspector,
    qdrant_service,
):

    configure_storage(
        qdrant_service,
        [
            make_point(),
            make_point(),
        ],
    )

    with pytest.raises(
        StorageInspectionIntegrityError
    ):

        inspector.inspect_document(
            DOCUMENT_ID
        )


def test_count_changes_during_inspection(
    inspector,
    qdrant_service,
):

    qdrant_service.client.count.side_effect = [
        count_response(1),
        count_response(2),
    ]

    qdrant_service.client.scroll.return_value = (
        [make_point()],
        None,
    )

    with pytest.raises(
        StorageInspectionIntegrityError
    ):

        inspector.inspect_document(
            DOCUMENT_ID
        )


def test_incomplete_pagination(
    inspector,
    qdrant_service,
):

    qdrant_service.client.count.return_value = (
        count_response(2)
    )

    qdrant_service.client.scroll.return_value = (
        [make_point()],
        None,
    )

    with pytest.raises(
        StorageInspectionIntegrityError
    ):

        inspector.inspect_document(
            DOCUMENT_ID
        )


def test_repeated_offset(
    inspector,
    qdrant_service,
):

    qdrant_service.client.count.return_value = (
        count_response(3)
    )

    qdrant_service.client.scroll.side_effect = [
        ([make_point(POINT_A)], POINT_C),
        ([make_point(POINT_B)], POINT_C),
    ]

    with pytest.raises(
        StorageInspectionIntegrityError,
        match="Repeated pagination",
    ):

        inspector.inspect_document(
            DOCUMENT_ID
        )


def test_empty_continuation_page(
    inspector,
    qdrant_service,
):

    qdrant_service.client.count.return_value = (
        count_response(1)
    )

    qdrant_service.client.scroll.return_value = (
        [],
        POINT_A,
    )

    with pytest.raises(
        StorageInspectionIntegrityError
    ):

        inspector.inspect_document(
            DOCUMENT_ID
        )


def test_count_failure(
    inspector,
    qdrant_service,
):

    qdrant_service.client.count.side_effect = (
        RuntimeError("Database unavailable")
    )

    with pytest.raises(
        StorageInspectionUnavailableError
    ):

        inspector.inspect_document(
            DOCUMENT_ID
        )


def test_scroll_failure(
    inspector,
    qdrant_service,
):

    qdrant_service.client.count.return_value = (
        count_response(1)
    )

    qdrant_service.client.scroll.side_effect = (
        RuntimeError("Scroll unavailable")
    )

    with pytest.raises(
        StorageInspectionUnavailableError
    ):

        inspector.inspect_document(
            DOCUMENT_ID
        )


def test_collection_validation_failure(
    inspector,
    qdrant_service,
):

    qdrant_service.validate_collection.side_effect = (
        RuntimeError("Incompatible collection")
    )

    with pytest.raises(
        RuntimeError,
        match="Incompatible collection",
    ):

        inspector.inspect_document(
            DOCUMENT_ID
        )

    qdrant_service.client.count.assert_not_called()


def test_point_limit(qdrant_service):

    inspector = QdrantStorageInspector(
        qdrant_service=qdrant_service,
        max_points=1,
    )

    qdrant_service.client.count.return_value = (
        count_response(2)
    )

    with pytest.raises(
        StorageInspectionLimitError
    ):

        inspector.inspect_document(
            DOCUMENT_ID
        )


def test_read_only_inspection(
    inspector,
    qdrant_service,
):

    configure_storage(
        qdrant_service,
        [make_point()],
    )

    inspector.inspect_document(
        DOCUMENT_ID
    )

    qdrant_service.ensure_collection.assert_not_called()

    qdrant_service.client.upsert.assert_not_called()

    qdrant_service.client.delete.assert_not_called()

    qdrant_service.client.create_collection.assert_not_called()

    qdrant_service.client.set_payload.assert_not_called()


def test_exact_count_and_filter(
    inspector,
    qdrant_service,
):

    configure_storage(
        qdrant_service,
        [make_point()],
    )

    inspector.inspect_document(
        DOCUMENT_ID
    )

    assert (
        qdrant_service.client.count.call_count
        == 2
    )

    kwargs = (
        qdrant_service.client.count
        .call_args.kwargs
    )

    assert kwargs["exact"] is True

    condition = kwargs[
        "count_filter"
    ].must[0]

    assert condition.key == "document_id"

    assert condition.match.value == DOCUMENT_ID


def test_metrics(
    inspector,
    qdrant_service,
):

    configure_storage(
        qdrant_service,
        [make_point()],
    )

    result = inspector.inspect_document(
        DOCUMENT_ID
    )

    assert result.total_ms >= 0

    assert result.storage_inspection_ms >= 0

    assert result.collection_validation_ms >= 0
