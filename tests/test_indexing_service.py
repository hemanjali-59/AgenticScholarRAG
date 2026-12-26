
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from qdrant_client import models

from backend.core.config import settings

from backend.indexing.indexing_service import (
    VectorIndexingService,
)

from backend.indexing.exceptions import (
    IndexingConfigurationError,
    IndexingInputError,
    IndexingWriteError,
    IndexingVerificationError,
)


@pytest.fixture
def components():

    tokenizer = Mock()

    embedding = Mock()

    qdrant = Mock()

    builder = Mock()

    for component in (
        embedding,
        qdrant,
        builder,
    ):
        component.model_name = (
            settings.embedding_model_name
        )

        component.model_revision = (
            settings.embedding_model_revision
        )

        component.dimensions = (
            settings.embedding_dimensions
        )

    embedding.tokenizer = tokenizer

    builder.tokenizer = tokenizer

    qdrant.collection_name = "test_documents"

    qdrant.client = Mock()

    qdrant.ensure_collection.return_value = {
        "compatible": True,
    }

    return embedding, qdrant, builder


@pytest.fixture
def service(components):

    embedding, qdrant, builder = components

    return VectorIndexingService(
        embedding_service=embedding,
        qdrant_service=qdrant,
        point_builder=builder,
        batch_size=2,
        verify_writes=True,
    )


def make_point(index):

    vector = [0.0] * settings.embedding_dimensions

    vector[0] = 1.0

    return models.PointStruct(
        id=index,
        vector=vector,
        payload={
            "document_id": "a" * 64,
            "chunk_index": index,
            "text": f"Research chunk {index}",
        },
    )


def make_record(point):

    return SimpleNamespace(
        id=point.id,
        vector=list(point.vector),
        payload=dict(point.payload),
    )

# =====================================================
# Configuration validation
# =====================================================


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, -32, 1.5, True, "32"],
)
def test_invalid_batch_size(
    components,
    batch_size,
):

    embedding, qdrant, builder = components

    with pytest.raises(
        IndexingConfigurationError
    ):

        VectorIndexingService(
            embedding_service=embedding,
            qdrant_service=qdrant,
            point_builder=builder,
            batch_size=batch_size,
        )


@pytest.mark.parametrize(
    "value",
    [0, 1, "true", [], {}],
)
def test_invalid_verification_flag(
    components,
    value,
):

    embedding, qdrant, builder = components

    with pytest.raises(
        IndexingConfigurationError
    ):

        VectorIndexingService(
            embedding_service=embedding,
            qdrant_service=qdrant,
            point_builder=builder,
            verify_writes=value,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", "incorrect-model"),
        ("model_revision", "incorrect-revision"),
        ("dimensions", 768),
    ],
)
def test_incompatible_components(
    components,
    field,
    value,
):

    embedding, qdrant, builder = components

    setattr(builder, field, value)

    with pytest.raises(
        IndexingConfigurationError
    ):

        VectorIndexingService(
            embedding_service=embedding,
            qdrant_service=qdrant,
            point_builder=builder,
        )


def test_tokenizer_mismatch(components):

    embedding, qdrant, builder = components

    builder.tokenizer = Mock()

    with pytest.raises(
        IndexingConfigurationError
    ):

        VectorIndexingService(
            embedding_service=embedding,
            qdrant_service=qdrant,
            point_builder=builder,
        )

# =====================================================
# Input validation
# =====================================================


@pytest.mark.parametrize(
    "document",
    [None, {}, [], "document", 123],
)
def test_invalid_document(service, document):

    with pytest.raises(IndexingInputError):

        service.index_document(document)

    service.qdrant_service.ensure_collection.assert_not_called()

    service.embedding_service.embed_documents.assert_not_called()

# =====================================================
# Batch generation
# =====================================================


@pytest.mark.parametrize(
    "count,expected_sizes",
    [
        (0, []),
        (1, [1]),
        (2, [2]),
        (3, [2, 1]),
        (4, [2, 2]),
        (5, [2, 2, 1]),
        (7, [2, 2, 2, 1]),
    ],
)
def test_batch_sizes(
    service,
    count,
    expected_sizes,
):

    points = [
        make_point(i)
        for i in range(count)
    ]

    batches = list(
        service._iter_batches(points)
    )

    assert [
        len(batch)
        for batch in batches
    ] == expected_sizes

    flattened = [
        point.id
        for batch in batches
        for point in batch
    ]

    assert flattened == list(range(count))

# =====================================================
# Database writes
# =====================================================


def test_completed_write(service):

    client = service.qdrant_service.client

    client.upsert.return_value = (
        SimpleNamespace(
            status=models.UpdateStatus.COMPLETED
        )
    )

    points = [
        make_point(1),
        make_point(2),
    ]

    service._write_batch(
        points,
        batch_number=1,
        confirmed_points=0,
    )

    client.upsert.assert_called_once_with(
        collection_name="test_documents",
        points=points,
        wait=True,
    )


@pytest.mark.parametrize(
    "status",
    [
        models.UpdateStatus.ACKNOWLEDGED,
        models.UpdateStatus.WAIT_TIMEOUT,
    ],
)
def test_unconfirmed_write(
    service,
    status,
):

    service.qdrant_service.client.upsert.return_value = (
        SimpleNamespace(status=status)
    )

    with pytest.raises(IndexingWriteError):

        service._write_batch(
            [make_point(1)],
            batch_number=1,
            confirmed_points=0,
        )


def test_connection_failure(service):

    service.qdrant_service.client.upsert.side_effect = (
        ConnectionError("Database unavailable")
    )

    with pytest.raises(
        IndexingWriteError,
        match="Previously confirmed points: 2",
    ):

        service._write_batch(
            [make_point(3)],
            batch_number=2,
            confirmed_points=2,
        )

# =====================================================
# Read-after-write verification
# =====================================================


def test_successful_verification(service):

    points = [
        make_point(1),
        make_point(2),
    ]

    service.qdrant_service.client.retrieve.return_value = [
        make_record(points[1]),
        make_record(points[0]),
    ]

    assert service._verify_batch(points) == 2


def test_missing_point(service):

    points = [
        make_point(1),
        make_point(2),
    ]

    service.qdrant_service.client.retrieve.return_value = [
        make_record(points[0])
    ]

    with pytest.raises(
        IndexingVerificationError,
        match="point IDs",
    ):

        service._verify_batch(points)


def test_unexpected_point(service):

    service.qdrant_service.client.retrieve.return_value = [
        make_record(make_point(99))
    ]

    with pytest.raises(
        IndexingVerificationError,
        match="point IDs",
    ):

        service._verify_batch(
            [make_point(1)]
        )


def test_duplicate_retrieved_points(service):

    point = make_point(1)

    service.qdrant_service.client.retrieve.return_value = [
        make_record(point),
        make_record(point),
    ]

    with pytest.raises(
        IndexingVerificationError
    ):

        service._verify_batch([point])


def test_payload_mismatch(service):

    point = make_point(1)

    record = make_record(point)

    record.payload["text"] = "Incorrect text"

    service.qdrant_service.client.retrieve.return_value = [
        record
    ]

    with pytest.raises(
        IndexingVerificationError,
        match="Payload mismatch",
    ):

        service._verify_batch([point])


@pytest.mark.parametrize(
    "vector",
    [
        None,
        {},
        "invalid",
    ],
)
def test_missing_vector(service, vector):

    point = make_point(1)

    record = make_record(point)

    record.vector = vector

    service.qdrant_service.client.retrieve.return_value = [
        record
    ]

    with pytest.raises(
        IndexingVerificationError,
        match="dense vector",
    ):

        service._verify_batch([point])


def test_incorrect_vector_dimensions(service):

    point = make_point(1)

    record = make_record(point)

    record.vector = [1.0, 0.0]

    service.qdrant_service.client.retrieve.return_value = [
        record
    ]

    with pytest.raises(
        IndexingVerificationError,
        match="shape mismatch",
    ):

        service._verify_batch([point])


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_vector(service, value):

    point = make_point(1)

    record = make_record(point)

    record.vector[0] = value

    service.qdrant_service.client.retrieve.return_value = [
        record
    ]

    with pytest.raises(
        IndexingVerificationError,
        match="Non-finite",
    ):

        service._verify_batch([point])


def test_incorrect_vector_values(service):

    point = make_point(1)

    record = make_record(point)

    record.vector[0] = 0.0

    record.vector[1] = 1.0

    service.qdrant_service.client.retrieve.return_value = [
        record
    ]

    with pytest.raises(
        IndexingVerificationError,
        match="Stored vector mismatch",
    ):

        service._verify_batch([point])


def test_small_float_difference(service):

    point = make_point(1)

    record = make_record(point)

    record.vector[1] = 1e-8

    service.qdrant_service.client.retrieve.return_value = [
        record
    ]

    assert service._verify_batch([point]) == 1


def test_retrieval_failure(service):

    service.qdrant_service.client.retrieve.side_effect = (
        ConnectionError("Read failed")
    )

    with pytest.raises(
        IndexingVerificationError,
        match="Could not retrieve",
    ):

        service._verify_batch(
            [make_point(1)]
        )

# =====================================================
# Document point count
# =====================================================


@pytest.mark.parametrize(
    "count",
    [0, 1, 39, 1000],
)
def test_document_point_count(service, count):

    client = service.qdrant_service.client

    client.count.return_value = (
        SimpleNamespace(count=count)
    )

    document_id = "a" * 64

    assert (
        service.count_document_points(document_id)
        == count
    )

    kwargs = client.count.call_args.kwargs

    assert kwargs["exact"] is True

    assert (
        kwargs["collection_name"]
        == "test_documents"
    )

    condition = kwargs["count_filter"].must[0]

    assert condition.key == "document_id"

    assert condition.match.value == document_id


def test_count_failure(service):

    service.qdrant_service.client.count.side_effect = (
        ConnectionError("Count failed")
    )

    with pytest.raises(
        IndexingVerificationError
    ):

        service.count_document_points("a" * 64)


class FakeVectorDatabase:
    """Stateful database for failure injection."""

    def __init__(self):

        self.points = {}

        self.write_calls = 0

        self.fail_on_call = None

        self.fail_after_apply = False

    def upsert(
        self,
        collection_name,
        points,
        wait=True,
    ):

        self.write_calls += 1

        should_fail = (
            self.write_calls == self.fail_on_call
        )

        if should_fail and not self.fail_after_apply:

            raise ConnectionError(
                "Failure before applying batch"
            )

        for point in points:

            self.points[str(point.id)] = (
                make_record(point)
            )

        if should_fail and self.fail_after_apply:

            raise ConnectionError(
                "Response lost after applying batch"
            )

        return SimpleNamespace(
            status=models.UpdateStatus.COMPLETED
        )

    def retrieve(
        self,
        collection_name,
        ids,
        with_payload=True,
        with_vectors=True,
    ):

        records = []

        for point_id in ids:

            key = str(point_id)

            if key not in self.points:
                continue

            point = self.points[key]

            records.append(
                SimpleNamespace(
                    id=point.id,
                    payload=(
                        dict(point.payload)
                        if with_payload
                        else None
                    ),
                    vector=(
                        list(point.vector)
                        if with_vectors
                        else None
                    ),
                )
            )

        return records

    def count(
        self,
        collection_name,
        count_filter,
        exact=True,
    ):

        document_id = (
            count_filter.must[0].match.value
        )

        return SimpleNamespace(
            count=sum(
                point.payload["document_id"]
                == document_id
                for point in self.points.values()
            )
        )


@pytest.fixture
def recovery_environment(
    components,
    tmp_path,
):

    import pymupdf

    from backend.ingestion.pipeline import (
        DocumentIngestionPipeline,
    )

    embedding, qdrant, builder = components

    pdf_path = tmp_path / "recovery.pdf"

    pdf = pymupdf.open()

    for i in range(5):

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            f"Research experiment page {i + 1}. "
            "Machine learning supports "
            "scientific analysis.",
        )

    pdf.save(str(pdf_path))

    pdf.close()

    document = (
        DocumentIngestionPipeline().ingest(
            pdf_path
        )
    )

    assert len(document.chunks) == 5

    points = []

    for chunk in document.chunks:

        vector = [
            0.0
        ] * settings.embedding_dimensions

        vector[0] = 1.0

        points.append(
            models.PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload={
                    "document_id": chunk.document_id,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                },
            )
        )

    embedding.embed_documents.return_value = (
        np.asarray(
            [
                point.vector
                for point in points
            ],
            dtype=np.float32,
        )
    )

    builder.build_points.return_value = points

    database = FakeVectorDatabase()

    qdrant.client = database

    service = VectorIndexingService(
        embedding_service=embedding,
        qdrant_service=qdrant,
        point_builder=builder,
        batch_size=2,
        verify_writes=True,
    )

    return service, database, document, points

# =====================================================
# Full indexing workflow
# =====================================================


def test_complete_indexing_workflow(
    recovery_environment,
):

    service, database, document, points = (
        recovery_environment
    )

    result = service.index_document(document)

    assert result.points_written == 5

    assert result.verified_points == 5

    assert result.batches_completed == 3

    assert result.document_point_count == 5

    assert len(database.points) == 5

    assert database.write_calls == 3

    assert result.point_ids == [
        str(point.id)
        for point in points
    ]


def test_repeated_indexing(
    recovery_environment,
):

    service, database, document, points = (
        recovery_environment
    )

    first = service.index_document(document)

    second = service.index_document(document)

    assert first.point_ids == second.point_ids

    assert len(database.points) == 5

    assert second.document_point_count == 5

    assert database.write_calls == 6


@pytest.mark.parametrize(
    "fail_after_apply,expected_partial_count",
    [
        (False, 2),
        (True, 4),
    ],
)
def test_partial_write_recovery(
    recovery_environment,
    fail_after_apply,
    expected_partial_count,
):

    service, database, document, points = (
        recovery_environment
    )

    database.fail_on_call = 2

    database.fail_after_apply = (
        fail_after_apply
    )

    with pytest.raises(IndexingWriteError):

        service.index_document(document)

    assert (
        len(database.points)
        == expected_partial_count
    )

    assert database.write_calls == 2

    # Restore database connectivity.

    database.fail_on_call = None

    result = service.index_document(document)

    assert result.points_written == 5

    assert result.verified_points == 5

    assert result.document_point_count == 5

    assert result.batches_completed == 3

    assert len(database.points) == 5

    assert set(database.points) == {
        str(point.id)
        for point in points
    }


def test_reject_stale_chunk_ids(
    recovery_environment,
):

    service, database, document, points = (
        recovery_environment
    )

    stale = make_point(999)

    stale.payload["document_id"] = (
        document.metadata.document_id
    )

    database.points["999"] = (
        make_record(stale)
    )

    with pytest.raises(
        IndexingInputError,
        match="unexpected or stale",
    ):

        service.index_document(document)

    assert database.write_calls == 0

    assert len(database.points) == 1


def test_indexing_without_vector_verification(
    recovery_environment,
):

    service, database, document, points = (
        recovery_environment
    )

    service.verify_writes = False

    result = service.index_document(document)

    assert result.points_written == 5

    assert result.verified_points == 0

    assert result.verification_performed is False

    assert result.document_point_count == 5


def test_embedding_failure_prevents_writes(
    recovery_environment,
):

    service, database, document, points = (
        recovery_environment
    )

    service.embedding_service.embed_documents.side_effect = (
        RuntimeError("Embedding generation failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding generation failed",
    ):

        service.index_document(document)

    assert database.write_calls == 0

    assert len(database.points) == 0


def test_point_construction_failure_prevents_writes(
    recovery_environment,
):

    service, database, document, points = (
        recovery_environment
    )

    service.point_builder.build_points.side_effect = (
        RuntimeError("Point construction failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Point construction failed",
    ):

        service.index_document(document)

    assert database.write_calls == 0

    assert len(database.points) == 0
