
import logging

from functools import lru_cache
from threading import RLock

from qdrant_client import QdrantClient, models

from backend.core.config import settings

from backend.services.qdrant_exceptions import (
    QdrantConnectionError,
    CollectionCreationError,
    CollectionNotFoundError,
    CollectionConfigurationError,
    CollectionInspectionError,
    EmbeddingCompatibilityError,
)

logger = logging.getLogger(__name__)


class QdrantService:
    """Manage ScholarRAG's persistent vector database."""

    def __init__(
        self,
        client: QdrantClient | None=None,
        collection_name: str | None=None,
    ):
        self.client = (
            client
            if client is not None
            else QdrantClient(
                url=settings.qdrant_url,
                timeout=settings.qdrant_timeout,
                prefer_grpc=False,
            )
        )

        self.collection_name = (
            settings.qdrant_collection
            if collection_name is None
            else collection_name
        )

        self.dimensions = settings.embedding_dimensions

        self.model_name = (
            settings.embedding_model_name
        )

        self.model_revision = (
            settings.embedding_model_revision
        )

        self.schema_version = (
            settings.qdrant_collection_schema_version
        )

        self._lock = RLock()

        self._validate_configuration()

    # -------------------------------------------------
    # Local configuration validation
    # -------------------------------------------------

    def _validate_configuration(self) -> None:
        if not self.collection_name.strip():
            raise CollectionConfigurationError(
                "Collection name cannot be empty."
            )

        if self.dimensions <= 0:
            raise CollectionConfigurationError(
                "Vector dimensions must be positive."
            )

        try:
            self.distance = models.Distance(
                settings.qdrant_distance
            )

        except ValueError as exc:
            raise CollectionConfigurationError(
                "Unsupported Qdrant distance metric."
            ) from exc

        if self.distance != models.Distance.COSINE:
            raise CollectionConfigurationError(
                "ScholarRAG currently requires "
                "cosine similarity."
            )

        if not self.model_name.strip():
            raise CollectionConfigurationError(
                "Embedding model name cannot be empty."
            )

        if not self.model_revision.strip():
            raise CollectionConfigurationError(
                "Embedding model revision cannot be empty."
            )

    # -------------------------------------------------
    # Existing health and connection methods
    # -------------------------------------------------

    def health_check(self) -> bool:
        try:
            self.client.get_collections()

            return True

        except Exception:
            logger.exception(
                "Qdrant health check failed."
            )

            return False

    def list_collections(self) -> list[str]:
        try:
            response = (
                self.client.get_collections()
            )

            return [
                collection.name
                for collection in response.collections
            ]

        except Exception as exc:
            raise QdrantConnectionError(
                "Could not list Qdrant collections."
            ) from exc

    def collection_exists(self) -> bool:
        try:
            return self.client.collection_exists(
                collection_name=self.collection_name,
            )

        except Exception as exc:
            raise QdrantConnectionError(
                "Could not check collection existence."
            ) from exc

    # -------------------------------------------------
    # Collection metadata
    # -------------------------------------------------

    def expected_metadata(self) -> dict:
        return {
            "application": "ScholarRAG",
            "schema_version": self.schema_version,
            "embedding_model": self.model_name,
            "embedding_model_revision": (
                self.model_revision
            ),
            "embedding_dimensions": self.dimensions,
            "embedding_normalized": True,
            "embedding_dtype": "float32",
        }

    # -------------------------------------------------
    # Collection inspection
    # -------------------------------------------------

    def get_collection_info(self):
        if not self.collection_exists():
            raise CollectionNotFoundError(
                f"Collection '{self.collection_name}' "
                "does not exist."
            )

        try:
            return self.client.get_collection(
                collection_name=self.collection_name,
            )

        except Exception as exc:
            raise CollectionInspectionError(
                f"Could not inspect collection "
                f"'{self.collection_name}'."
            ) from exc

    # -------------------------------------------------
    # Existing collection compatibility validation
    # -------------------------------------------------

    def validate_collection(
        self,
        info=None,
    ) -> bool:

        if info is None:
            info = self.get_collection_info()

        vectors = info.config.params.vectors

        # Current schema uses one unnamed dense vector.
        if not isinstance(
            vectors,
            models.VectorParams,
        ):
            raise CollectionConfigurationError(
                "Expected a single unnamed dense vector."
            )

        if vectors.size != self.dimensions:
            raise CollectionConfigurationError(
                f"Vector dimension mismatch: "
                f"expected {self.dimensions}, "
                f"received {vectors.size}."
            )

        if vectors.distance != self.distance:
            raise CollectionConfigurationError(
                f"Distance metric mismatch: "
                f"expected {self.distance.value}, "
                f"received {vectors.distance.value}."
            )

        # None represents the server's default datatype.
        if vectors.datatype not in (
            None,
            models.Datatype.FLOAT32,
        ):
            raise CollectionConfigurationError(
                f"Unsupported vector datatype: "
                f"{vectors.datatype}."
            )

        # Validate model identity and schema metadata.
        metadata = getattr(
            info.config,
            "metadata",
            None,
        )

        if not isinstance(metadata, dict):
            raise EmbeddingCompatibilityError(
                "Collection has no compatible "
                "embedding metadata."
            )

        expected = self.expected_metadata()

        for key, expected_value in expected.items():
            actual_value = metadata.get(key)

            if actual_value != expected_value:
                raise EmbeddingCompatibilityError(
                    f"Collection metadata mismatch "
                    f"for '{key}': "
                    f"expected {expected_value!r}, "
                    f"received {actual_value!r}."
                )

        return True

    # -------------------------------------------------
    # Idempotent collection initialization
    # -------------------------------------------------

    def ensure_collection(self) -> dict:
        with self._lock:

            if self.collection_exists():
                info = self.get_collection_info()

                self.validate_collection(info)

                logger.info(
                    "Existing collection validated: %s",
                    self.collection_name,
                )

                return {
                    "collection_name": (
                        self.collection_name
                    ),
                    "created": False,
                    "compatible": True,
                    "dimensions": self.dimensions,
                    "distance": self.distance.value,
                }

            logger.info(
                "Creating collection: %s",
                self.collection_name,
            )

            try:
                created = (
                    self.client.create_collection(
                        collection_name=(
                            self.collection_name
                        ),
                        vectors_config=models.VectorParams(
                            size=self.dimensions,
                            distance=self.distance,
                            datatype=(
                                models.Datatype.FLOAT32
                            ),
                            on_disk=(
                                settings
                                .qdrant_on_disk_vectors
                            ),
                        ),
                        hnsw_config=models.HnswConfigDiff(
                            m=settings.qdrant_hnsw_m,
                            ef_construct=(
                                settings
                                .qdrant_hnsw_ef_construct
                            ),
                        ),
                        shard_number=(
                            settings.qdrant_shard_number
                        ),
                        replication_factor=(
                            settings
                            .qdrant_replication_factor
                        ),
                        on_disk_payload=(
                            settings.qdrant_on_disk_payload
                        ),
                        metadata=(
                            self.expected_metadata()
                        ),
                    )
                )

            except Exception as exc:
                raise CollectionCreationError(
                    f"Failed to create collection "
                    f"'{self.collection_name}'."
                ) from exc

            if not created:
                raise CollectionCreationError(
                    "Qdrant did not confirm "
                    "collection creation."
                )

            # Read the actual server configuration
            # instead of assuming creation was correct.
            info = self.get_collection_info()

            self.validate_collection(info)

            return {
                "collection_name": (
                    self.collection_name
                ),
                "created": True,
                "compatible": True,
                "dimensions": self.dimensions,
                "distance": self.distance.value,
            }

    # -------------------------------------------------
    # Collection statistics
    # -------------------------------------------------

    def collection_stats(self) -> dict:
        info = self.get_collection_info()

        self.validate_collection(info)

        params = info.config.params
        vectors = params.vectors

        return {
            "collection_name": self.collection_name,
            "status": info.status.value,
            "points_count": info.points_count,
            "indexed_vectors_count": (
                info.indexed_vectors_count
            ),
            "segments_count": info.segments_count,
            "dimensions": vectors.size,
            "distance": vectors.distance.value,
            "datatype": (
                vectors.datatype.value
                if vectors.datatype is not None
                else "float32"
            ),
            "on_disk_vectors": vectors.on_disk,
            "on_disk_payload": (
                params.on_disk_payload
            ),
            "shard_number": params.shard_number,
            "replication_factor": (
                params.replication_factor
            ),
            "hnsw_m": info.config.hnsw_config.m,
            "hnsw_ef_construct": (
                info.config.hnsw_config.ef_construct
            ),
            "metadata": getattr(
                info.config,
                "metadata",
                None,
            ),
            "compatible": True,
        }

    def close(self) -> None:
        self.client.close()


@lru_cache(maxsize=1)
def get_qdrant_service() -> QdrantService:
    return QdrantService()
