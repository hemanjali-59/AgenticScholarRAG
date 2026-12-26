
import logging

from qdrant_client import models

from backend.services.qdrant_service import (
    QdrantService,
    get_qdrant_service,
)

from backend.indexing.exceptions import (
    IndexingConfigurationError,
    IndexingWriteError,
    IndexingVerificationError,
)

logger = logging.getLogger(__name__)


class PayloadIndexManager:
    """Manage Qdrant payload indexes safely."""

    REQUIRED_INDEXES = {
        "document_id": models.PayloadSchemaType.KEYWORD,
        "filename": models.PayloadSchemaType.KEYWORD,
        "page_number": models.PayloadSchemaType.INTEGER,
        "section_title": models.PayloadSchemaType.KEYWORD,
        "chunk_index": models.PayloadSchemaType.INTEGER,
    }

    def __init__(
        self,
        qdrant_service: QdrantService | None=None,
    ):

        self.qdrant_service = (
            get_qdrant_service()
            if qdrant_service is None
            else qdrant_service
        )

        self.collection_name = (
            self.qdrant_service.collection_name
        )

    def ensure_indexes(self) -> dict:

        self.qdrant_service.ensure_collection()

        info = (
            self.qdrant_service.get_collection_info()
        )

        existing = info.payload_schema or {}

        created = []

        already_present = []

        # Check all existing indexes before creating any.

        for field, expected_type in (
            self.REQUIRED_INDEXES.items()
        ):

            if field in existing:

                actual_type = existing[field].data_type

                if actual_type.value != expected_type.value:

                    raise IndexingConfigurationError(
                        f"Payload index type mismatch "
                        f"for {field}: "
                        f"expected {expected_type.value}, "
                        f"found {actual_type.value}."
                    )

        # Create missing indexes.

        for field, expected_type in (
            self.REQUIRED_INDEXES.items()
        ):

            if field in existing:

                already_present.append(field)

                continue

            try:

                result = (
                    self.qdrant_service.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field,
                        field_schema=expected_type,
                        wait=True,
                    )
                )

            except Exception as exc:

                raise IndexingWriteError(
                    f"Could not create payload "
                    f"index for {field}."
                ) from exc

            if result.status != models.UpdateStatus.COMPLETED:

                raise IndexingWriteError(
                    f"Payload index creation "
                    f"not confirmed for {field}."
                )

            created.append(field)

            logger.info(
                "Created payload index: %s",
                field,
            )

        # Inspect the actual resulting schema.

        final_info = (
            self.qdrant_service.get_collection_info()
        )

        final_schema = final_info.payload_schema or {}

        for field, expected_type in (
            self.REQUIRED_INDEXES.items()
        ):

            if field not in final_schema:

                raise IndexingVerificationError(
                    f"Missing payload index: {field}."
                )

            if (
                final_schema[field].data_type.value
                != expected_type.value
            ):

                raise IndexingVerificationError(
                    f"Incorrect payload index "
                    f"type for {field}."
                )

        return {
            "collection_name": self.collection_name,
            "created_indexes": created,
            "existing_indexes": already_present,
            "required_index_count": len(
                self.REQUIRED_INDEXES
            ),
            "verified": True,
        }
