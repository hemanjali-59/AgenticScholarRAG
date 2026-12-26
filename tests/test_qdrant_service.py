
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from qdrant_client import QdrantClient, models

from backend.core.config import settings

from backend.services.qdrant_service import (
    QdrantService,
    get_qdrant_service,
)

from backend.services.qdrant_exceptions import (
    QdrantConnectionError,
    CollectionCreationError,
    CollectionNotFoundError,
    CollectionConfigurationError,
    CollectionInspectionError,
    EmbeddingCompatibilityError,
)

# =====================================================
# Fixtures
# =====================================================


@pytest.fixture
def client():
    return Mock(spec=QdrantClient)


@pytest.fixture
def service(client):
    return QdrantService(
        client=client,
        collection_name="test_scholar_documents",
    )


@pytest.fixture
def collection_info(service):
    vectors = models.VectorParams(
        size=service.dimensions,
        distance=models.Distance.COSINE,
        datatype=models.Datatype.FLOAT32,
        on_disk=False,
    )

    params = SimpleNamespace(
        vectors=vectors,
        on_disk_payload=True,
        shard_number=1,
        replication_factor=1,
    )

    config = SimpleNamespace(
        params=params,
        metadata=service.expected_metadata(),
        hnsw_config=SimpleNamespace(
            m=16,
            ef_construct=100,
        ),
    )

    return SimpleNamespace(
        config=config,
        status=models.CollectionStatus.GREEN,
        points_count=0,
        indexed_vectors_count=0,
        segments_count=8,
    )

# =====================================================
# Initialization and configuration
# =====================================================


def test_client_dependency_injection(service, client):
    assert service.client is client


def test_custom_collection_name(service):
    assert (
        service.collection_name
        == "test_scholar_documents"
    )


def test_default_collection_name(client):
    service = QdrantService(client=client)

    assert (
        service.collection_name
        == settings.qdrant_collection
    )


def test_default_embedding_dimensions(service):
    assert (
        service.dimensions
        == settings.embedding_dimensions
    )


def test_default_distance(service):
    assert service.distance == models.Distance.COSINE


@pytest.mark.parametrize("name", ["", " ", "\t"])
def test_empty_collection_name_rejected(client, name):
    with pytest.raises(CollectionConfigurationError):
        QdrantService(
            client=client,
            collection_name=name,
        )


@pytest.mark.parametrize(
    "distance",
    ["invalid", "Euclid", "Dot"],
)
def test_unsupported_distance_rejected(
    client,
    monkeypatch,
    distance,
):
    monkeypatch.setattr(
        settings,
        "qdrant_distance",
        distance,
    )

    with pytest.raises(CollectionConfigurationError):
        QdrantService(client=client)


def test_invalid_dimensions_rejected(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "embedding_dimensions",
        0,
    )

    with pytest.raises(CollectionConfigurationError):
        QdrantService(client=client)


@pytest.mark.parametrize(
    "field",
    [
        "embedding_model_name",
        "embedding_model_revision",
    ],
)
def test_empty_model_identity_rejected(
    client,
    monkeypatch,
    field,
):
    monkeypatch.setattr(settings, field, "")

    with pytest.raises(CollectionConfigurationError):
        QdrantService(client=client)

# =====================================================
# Health and connection
# =====================================================


def test_health_check_success(service, client):
    client.get_collections.return_value = (
        SimpleNamespace(collections=[])
    )

    assert service.health_check() is True

    client.get_collections.assert_called_once()


def test_health_check_failure(service, client):
    client.get_collections.side_effect = (
        ConnectionError("Server unavailable")
    )

    assert service.health_check() is False


def test_list_empty_collections(service, client):
    client.get_collections.return_value = (
        SimpleNamespace(collections=[])
    )

    assert service.list_collections() == []


def test_list_existing_collections(service, client):
    client.get_collections.return_value = (
        SimpleNamespace(
            collections=[
                SimpleNamespace(name="papers"),
                SimpleNamespace(name="articles"),
            ]
        )
    )

    assert service.list_collections() == [
        "papers",
        "articles",
    ]


def test_list_collections_failure(service, client):
    client.get_collections.side_effect = (
        ConnectionError("Unavailable")
    )

    with pytest.raises(QdrantConnectionError):
        service.list_collections()


@pytest.mark.parametrize("exists", [True, False])
def test_collection_exists(service, client, exists):
    client.collection_exists.return_value = exists

    assert service.collection_exists() is exists

    client.collection_exists.assert_called_once_with(
        collection_name=service.collection_name,
    )


def test_collection_exists_failure(service, client):
    client.collection_exists.side_effect = (
        ConnectionError("Unavailable")
    )

    with pytest.raises(QdrantConnectionError):
        service.collection_exists()

# =====================================================
# Metadata
# =====================================================


def test_expected_metadata(service):
    assert service.expected_metadata() == {
        "application": "ScholarRAG",
        "schema_version": service.schema_version,
        "embedding_model": service.model_name,
        "embedding_model_revision": (
            service.model_revision
        ),
        "embedding_dimensions": service.dimensions,
        "embedding_normalized": True,
        "embedding_dtype": "float32",
    }


def test_metadata_returns_independent_dictionary(service):
    metadata = service.expected_metadata()

    metadata["embedding_model"] = "changed"

    assert (
        service.expected_metadata()["embedding_model"]
        == service.model_name
    )

# =====================================================
# Collection inspection
# =====================================================


def test_get_collection_info(
    service,
    client,
    collection_info,
):
    client.collection_exists.return_value = True

    client.get_collection.return_value = (
        collection_info
    )

    assert (
        service.get_collection_info()
        is collection_info
    )

    client.get_collection.assert_called_once_with(
        collection_name=service.collection_name,
    )


def test_get_missing_collection(service, client):
    client.collection_exists.return_value = False

    with pytest.raises(CollectionNotFoundError):
        service.get_collection_info()

    client.get_collection.assert_not_called()


def test_collection_inspection_failure(
    service,
    client,
):
    client.collection_exists.return_value = True

    client.get_collection.side_effect = (
        RuntimeError("Inspection failed")
    )

    with pytest.raises(CollectionInspectionError):
        service.get_collection_info()

# =====================================================
# Vector compatibility
# =====================================================


def test_compatible_collection(
    service,
    collection_info,
):
    assert (
        service.validate_collection(collection_info)
        is True
    )


def test_validate_collection_without_info(
    service,
    client,
    collection_info,
):
    client.collection_exists.return_value = True
    client.get_collection.return_value = collection_info

    assert service.validate_collection() is True


@pytest.mark.parametrize("dimensions", [128, 768, 1536])
def test_dimension_mismatch(
    service,
    collection_info,
    dimensions,
):
    collection_info.config.params.vectors.size = (
        dimensions
    )

    with pytest.raises(
        CollectionConfigurationError,
        match="dimension mismatch",
    ):
        service.validate_collection(collection_info)


@pytest.mark.parametrize(
    "distance",
    [
        models.Distance.DOT,
        models.Distance.EUCLID,
    ],
)
def test_distance_mismatch(
    service,
    collection_info,
    distance,
):
    collection_info.config.params.vectors.distance = (
        distance
    )

    with pytest.raises(
        CollectionConfigurationError,
        match="Distance metric mismatch",
    ):
        service.validate_collection(collection_info)


def test_default_datatype_accepted(
    service,
    collection_info,
):
    collection_info.config.params.vectors.datatype = None

    assert (
        service.validate_collection(collection_info)
        is True
    )


def test_incompatible_datatype(
    service,
    collection_info,
):
    collection_info.config.params.vectors.datatype = (
        models.Datatype.UINT8
    )

    with pytest.raises(
        CollectionConfigurationError,
        match="Unsupported vector datatype",
    ):
        service.validate_collection(collection_info)


def test_named_vectors_rejected(
    service,
    collection_info,
):
    original = collection_info.config.params.vectors

    collection_info.config.params.vectors = {
        "dense": original,
    }

    with pytest.raises(
        CollectionConfigurationError,
        match="unnamed dense vector",
    ):
        service.validate_collection(collection_info)


def test_missing_vector_configuration(
    service,
    collection_info,
):
    collection_info.config.params.vectors = None

    with pytest.raises(CollectionConfigurationError):
        service.validate_collection(collection_info)

# =====================================================
# Embedding metadata compatibility
# =====================================================


@pytest.mark.parametrize("metadata", [None, {}, []])
def test_missing_metadata_rejected(
    service,
    collection_info,
    metadata,
):
    collection_info.config.metadata = metadata

    with pytest.raises(EmbeddingCompatibilityError):
        service.validate_collection(collection_info)


@pytest.mark.parametrize(
    "key,value",
    [
        ("application", "AnotherApplication"),
        ("schema_version", "2.0.0"),
        ("embedding_model", "another-model"),
        ("embedding_model_revision", "wrong-revision"),
        ("embedding_dimensions", 768),
        ("embedding_normalized", False),
        ("embedding_dtype", "float16"),
    ],
)
def test_metadata_mismatch(
    service,
    collection_info,
    key,
    value,
):
    collection_info.config.metadata[key] = value

    with pytest.raises(
        EmbeddingCompatibilityError,
        match=key,
    ):
        service.validate_collection(collection_info)


@pytest.mark.parametrize(
    "key",
    [
        "application",
        "schema_version",
        "embedding_model",
        "embedding_model_revision",
        "embedding_dimensions",
        "embedding_normalized",
        "embedding_dtype",
    ],
)
def test_required_metadata_missing(
    service,
    collection_info,
    key,
):
    del collection_info.config.metadata[key]

    with pytest.raises(EmbeddingCompatibilityError):
        service.validate_collection(collection_info)


def test_additional_metadata_allowed(
    service,
    collection_info,
):
    collection_info.config.metadata["description"] = (
        "Academic research collection"
    )

    assert (
        service.validate_collection(collection_info)
        is True
    )

# =====================================================
# Collection creation
# =====================================================


def test_create_new_collection(
    service,
    client,
    collection_info,
):
    client.collection_exists.side_effect = [
        False,
        True,
    ]

    client.create_collection.return_value = True

    client.get_collection.return_value = (
        collection_info
    )

    result = service.ensure_collection()

    assert result == {
        "collection_name": service.collection_name,
        "created": True,
        "compatible": True,
        "dimensions": service.dimensions,
        "distance": "Cosine",
    }

    client.create_collection.assert_called_once()


def test_collection_creation_parameters(
    service,
    client,
    collection_info,
):
    client.collection_exists.side_effect = [
        False,
        True,
    ]

    client.create_collection.return_value = True
    client.get_collection.return_value = collection_info

    service.ensure_collection()

    kwargs = client.create_collection.call_args.kwargs

    assert (
        kwargs["collection_name"]
        == service.collection_name
    )

    vectors = kwargs["vectors_config"]

    assert vectors.size == service.dimensions
    assert vectors.distance == models.Distance.COSINE
    assert vectors.datatype == models.Datatype.FLOAT32

    assert (
        vectors.on_disk
        == settings.qdrant_on_disk_vectors
    )

    assert (
        kwargs["hnsw_config"].m
        == settings.qdrant_hnsw_m
    )

    assert (
        kwargs["hnsw_config"].ef_construct
        == settings.qdrant_hnsw_ef_construct
    )

    assert (
        kwargs["shard_number"]
        == settings.qdrant_shard_number
    )

    assert (
        kwargs["replication_factor"]
        == settings.qdrant_replication_factor
    )

    assert (
        kwargs["on_disk_payload"]
        == settings.qdrant_on_disk_payload
    )

    assert (
        kwargs["metadata"]
        == service.expected_metadata()
    )


def test_existing_collection_not_recreated(
    service,
    client,
    collection_info,
):
    client.collection_exists.return_value = True
    client.get_collection.return_value = collection_info

    result = service.ensure_collection()

    assert result["created"] is False
    assert result["compatible"] is True

    client.create_collection.assert_not_called()
    client.delete_collection.assert_not_called()


def test_repeated_initialization(
    service,
    client,
    collection_info,
):
    client.collection_exists.side_effect = [
        False,
        True,
        True,
        True,
    ]

    client.create_collection.return_value = True
    client.get_collection.return_value = collection_info

    first = service.ensure_collection()
    second = service.ensure_collection()

    assert first["created"] is True
    assert second["created"] is False

    client.create_collection.assert_called_once()
    client.delete_collection.assert_not_called()


def test_creation_failure(service, client):
    client.collection_exists.return_value = False

    client.create_collection.side_effect = (
        RuntimeError("Creation failed")
    )

    with pytest.raises(CollectionCreationError):
        service.ensure_collection()


def test_creation_not_confirmed(service, client):
    client.collection_exists.return_value = False

    client.create_collection.return_value = False

    with pytest.raises(CollectionCreationError):
        service.ensure_collection()

    client.get_collection.assert_not_called()


def test_existing_incompatible_collection_preserved(
    service,
    client,
    collection_info,
):
    client.collection_exists.return_value = True

    collection_info.config.params.vectors.size = 768

    client.get_collection.return_value = collection_info

    with pytest.raises(CollectionConfigurationError):
        service.ensure_collection()

    client.create_collection.assert_not_called()
    client.delete_collection.assert_not_called()


def test_created_collection_is_validated(
    service,
    client,
    collection_info,
):
    client.collection_exists.side_effect = [
        False,
        True,
    ]

    client.create_collection.return_value = True

    collection_info.config.metadata = None

    client.get_collection.return_value = collection_info

    with pytest.raises(EmbeddingCompatibilityError):
        service.ensure_collection()

    client.delete_collection.assert_not_called()


def test_initialization_connection_failure(
    service,
    client,
):
    client.collection_exists.side_effect = (
        ConnectionError("Unavailable")
    )

    with pytest.raises(QdrantConnectionError):
        service.ensure_collection()

    client.create_collection.assert_not_called()

# =====================================================
# Collection statistics
# =====================================================


def test_collection_statistics(
    service,
    client,
    collection_info,
):
    client.collection_exists.return_value = True
    client.get_collection.return_value = collection_info

    stats = service.collection_stats()

    assert stats["collection_name"] == (
        service.collection_name
    )

    assert stats["status"] == "green"
    assert stats["points_count"] == 0
    assert stats["indexed_vectors_count"] == 0
    assert stats["segments_count"] == 8
    assert stats["dimensions"] == service.dimensions
    assert stats["distance"] == "Cosine"
    assert stats["datatype"] == "float32"
    assert stats["on_disk_vectors"] is False
    assert stats["on_disk_payload"] is True
    assert stats["shard_number"] == 1
    assert stats["replication_factor"] == 1
    assert stats["hnsw_m"] == 16
    assert stats["hnsw_ef_construct"] == 100
    assert stats["compatible"] is True

    assert stats["metadata"] == (
        service.expected_metadata()
    )


def test_statistics_with_existing_points(
    service,
    client,
    collection_info,
):
    client.collection_exists.return_value = True

    collection_info.points_count = 39

    client.get_collection.return_value = collection_info

    stats = service.collection_stats()

    assert stats["points_count"] == 39


def test_statistics_default_datatype(
    service,
    client,
    collection_info,
):
    client.collection_exists.return_value = True

    collection_info.config.params.vectors.datatype = None

    client.get_collection.return_value = collection_info

    assert (
        service.collection_stats()["datatype"]
        == "float32"
    )


def test_statistics_rejects_incompatible_collection(
    service,
    client,
    collection_info,
):
    client.collection_exists.return_value = True

    collection_info.config.metadata = None

    client.get_collection.return_value = collection_info

    with pytest.raises(EmbeddingCompatibilityError):
        service.collection_stats()

# =====================================================
# Resource management and service caching
# =====================================================


def test_close_client(service, client):
    service.close()

    client.close.assert_called_once()


def test_cached_service(monkeypatch):
    get_qdrant_service.cache_clear()

    fake_client = Mock(spec=QdrantClient)

    factory = Mock(return_value=fake_client)

    monkeypatch.setattr(
        "backend.services.qdrant_service.QdrantClient",
        factory,
    )

    try:
        first = get_qdrant_service()
        second = get_qdrant_service()

        assert first is second

        factory.assert_called_once()

    finally:
        get_qdrant_service.cache_clear()
