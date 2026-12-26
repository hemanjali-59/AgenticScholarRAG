

class IndexingError(Exception):
    """Base exception for vector indexing."""


class IndexingConfigurationError(IndexingError):
    """Invalid indexing configuration."""


class IndexingInputError(IndexingError):
    """Invalid document or chunk input."""


class PointConstructionError(IndexingError):
    """A valid Qdrant point could not be constructed."""


class VectorValidationError(PointConstructionError):
    """Embedding matrix failed validation."""


class PayloadValidationError(PointConstructionError):
    """Point payload failed schema validation."""


class IndexingWriteError(IndexingError):
    """A vector database write failed."""


class IndexingVerificationError(IndexingError):
    """Stored points failed post-write verification."""
