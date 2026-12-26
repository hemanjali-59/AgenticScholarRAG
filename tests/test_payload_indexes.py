
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from qdrant_client import models

from backend.indexing.payload_indexes import (
    PayloadIndexManager,
)

from backend.indexing.exceptions import (
    IndexingConfigurationError,
    IndexingWriteError,
    IndexingVerificationError,
)


@pytest.fixture
def environment():

    qdrant = Mock()

    qdrant.collection_name = "test_documents"

    schema = {}

    def get_collection_info():

        return SimpleNamespace(
            payload_schema=dict(schema)
        )

    def create_payload_index(
        collection_name,
        field_name,
        field_schema,
        wait,
    ):

        assert collection_name == "test_documents"

        assert wait is True

        schema[field_name] = SimpleNamespace(
            data_type=field_schema
        )

        return SimpleNamespace(
            status=models.UpdateStatus.COMPLETED
        )

    qdrant.get_collection_info.side_effect = (
        get_collection_info
    )

    qdrant.client.create_payload_index.side_effect = (
        create_payload_index
    )

    manager = PayloadIndexManager(
        qdrant_service=qdrant
    )

    return manager, qdrant, schema


def test_create_all_indexes(environment):

    manager, qdrant, schema = environment

    result = manager.ensure_indexes()

    assert result["verified"] is True

    assert result["required_index_count"] == 5

    assert len(result["created_indexes"]) == 5

    assert result["existing_indexes"] == []

    assert set(schema) == set(
        manager.REQUIRED_INDEXES
    )

    assert (
        qdrant.client.create_payload_index.call_count
        == 5
    )


def test_idempotent_index_creation(environment):

    manager, qdrant, schema = environment

    manager.ensure_indexes()

    result = manager.ensure_indexes()

    assert result["created_indexes"] == []

    assert len(result["existing_indexes"]) == 5

    assert result["verified"] is True

    assert (
        qdrant.client.create_payload_index.call_count
        == 5
    )


def test_create_only_missing_indexes(environment):

    manager, qdrant, schema = environment

    schema["document_id"] = SimpleNamespace(
        data_type=models.PayloadSchemaType.KEYWORD
    )

    result = manager.ensure_indexes()

    assert result["existing_indexes"] == [
        "document_id"
    ]

    assert len(result["created_indexes"]) == 4


@pytest.mark.parametrize(
    "field",
    list(PayloadIndexManager.REQUIRED_INDEXES),
)
def test_incompatible_index_type(
    environment,
    field,
):

    manager, qdrant, schema = environment

    expected = manager.REQUIRED_INDEXES[field]

    wrong_type = (
        models.PayloadSchemaType.INTEGER
        if expected == models.PayloadSchemaType.KEYWORD
        else models.PayloadSchemaType.KEYWORD
    )

    schema[field] = SimpleNamespace(
        data_type=wrong_type
    )

    with pytest.raises(
        IndexingConfigurationError,
        match="type mismatch",
    ):

        manager.ensure_indexes()

    qdrant.client.create_payload_index.assert_not_called()


def test_database_failure(environment):

    manager, qdrant, schema = environment

    qdrant.client.create_payload_index.side_effect = (
        ConnectionError("Database unavailable")
    )

    with pytest.raises(IndexingWriteError):

        manager.ensure_indexes()


@pytest.mark.parametrize(
    "status",
    [
        models.UpdateStatus.ACKNOWLEDGED,
        models.UpdateStatus.WAIT_TIMEOUT,
    ],
)
def test_unconfirmed_index_creation(
    environment,
    status,
):

    manager, qdrant, schema = environment

    qdrant.client.create_payload_index.side_effect = None

    qdrant.client.create_payload_index.return_value = (
        SimpleNamespace(status=status)
    )

    with pytest.raises(IndexingWriteError):

        manager.ensure_indexes()


def test_missing_index_after_creation(environment):

    manager, qdrant, schema = environment

    qdrant.client.create_payload_index.side_effect = None

    qdrant.client.create_payload_index.return_value = (
        SimpleNamespace(
            status=models.UpdateStatus.COMPLETED
        )
    )

    with pytest.raises(
        IndexingVerificationError,
        match="Missing payload index",
    ):

        manager.ensure_indexes()


def test_wrong_index_after_creation(environment):

    manager, qdrant, schema = environment

    def create_wrong_index(
        collection_name,
        field_name,
        field_schema,
        wait,
    ):

        schema[field_name] = SimpleNamespace(
            data_type=models.PayloadSchemaType.FLOAT
        )

        return SimpleNamespace(
            status=models.UpdateStatus.COMPLETED
        )

    qdrant.client.create_payload_index.side_effect = (
        create_wrong_index
    )

    with pytest.raises(
        IndexingVerificationError,
        match="Incorrect payload index",
    ):

        manager.ensure_indexes()


def test_recovery_after_partial_index_creation(
    environment,
):

    manager, qdrant, schema = environment

    original = (
        qdrant.client.create_payload_index.side_effect
    )

    def fail_on_page_index(**kwargs):

        if kwargs["field_name"] == "page_number":

            raise ConnectionError(
                "Index creation interrupted"
            )

        return original(**kwargs)

    qdrant.client.create_payload_index.side_effect = (
        fail_on_page_index
    )

    with pytest.raises(IndexingWriteError):

        manager.ensure_indexes()

    assert len(schema) == 2

    qdrant.client.create_payload_index.side_effect = (
        original
    )

    result = manager.ensure_indexes()

    assert len(result["existing_indexes"]) == 2

    assert len(result["created_indexes"]) == 3

    assert result["verified"] is True

    assert len(schema) == 5
