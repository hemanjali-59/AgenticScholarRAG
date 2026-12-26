

class QdrantServiceError(Exception):
    """Base exception for Qdrant operations."""


class QdrantConnectionError(QdrantServiceError):
    """Qdrant server connection failed."""


class CollectionCreationError(QdrantServiceError):
    """Collection creation failed."""


class CollectionNotFoundError(QdrantServiceError):
    """Requested collection does not exist."""


class CollectionConfigurationError(QdrantServiceError):
    """Collection configuration is incompatible."""


class CollectionInspectionError(QdrantServiceError):
    """Collection information could not be retrieved."""


class EmbeddingCompatibilityError(
    CollectionConfigurationError
):
    """Collection uses an incompatible embedding model."""
