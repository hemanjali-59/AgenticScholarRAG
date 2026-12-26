

class EmbeddingError(Exception):
    """Base exception for embedding operations."""


class EmbeddingModelLoadError(EmbeddingError):
    """Raised when the embedding model cannot be loaded."""


class EmbeddingInputError(EmbeddingError):
    """Raised when embedding input is invalid."""


class EmbeddingTokenLimitError(EmbeddingInputError):
    """Raised when input exceeds the model token capacity."""


class EmbeddingGenerationError(EmbeddingError):
    """Raised when neural embedding generation fails."""


class EmbeddingValidationError(EmbeddingError):
    """Raised when generated embeddings are invalid."""


class EmbeddingConfigurationError(EmbeddingError):
    """Raised when embedding configuration is incompatible."""
