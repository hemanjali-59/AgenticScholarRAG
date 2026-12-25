
import logging
from functools import lru_cache

from qdrant_client import QdrantClient

from backend.core.config import settings

logger = logging.getLogger(__name__)


class QdrantService:

    def __init__(self) -> None:
        self.client = QdrantClient(
            url=settings.qdrant_url,
            timeout=settings.qdrant_timeout,
            prefer_grpc=False
        )

        self.collection_name = settings.qdrant_collection

    def health_check(self) -> bool:
        """Check whether Qdrant Server is accessible."""

        try:
            self.client.get_collections()
            return True

        except Exception:
            logger.exception("Qdrant health check failed")
            return False

    def list_collections(self) -> list[str]:
        """Return the names of all available collections."""

        response = self.client.get_collections()

        return [
            collection.name
            for collection in response.collections
        ]

    def collection_exists(self) -> bool:
        """Check whether the configured collection exists."""

        return self.client.collection_exists(
            collection_name=self.collection_name
        )

    def close(self) -> None:
        """Release resources held by the client."""

        self.client.close()


@lru_cache(maxsize=1)
def get_qdrant_service() -> QdrantService:
    return QdrantService()
