
import logging

from functools import lru_cache
from threading import RLock
from typing import Any, Callable

import numpy as np
import torch

from backend.core.config import settings

from backend.services.tokenizer_service import (
    TokenizerService,
    get_tokenizer_service,
)

from backend.services.embedding_exceptions import (
    EmbeddingConfigurationError,
    EmbeddingGenerationError,
    EmbeddingInputError,
    EmbeddingModelLoadError,
    EmbeddingTokenLimitError,
    EmbeddingValidationError,
)

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Local neural embedding generation for documents and queries."""

    def __init__(
        self,
        tokenizer: TokenizerService | None=None,
        model: Any | None=None,
        model_factory: Callable[[], Any] | None=None,
        batch_size: int | None=None,
        use_query_instruction: bool | None=None,
    ) -> None:

        self.model_name = settings.embedding_model_name
        self.model_revision = settings.embedding_model_revision
        self.dimensions = settings.embedding_dimensions
        self.max_tokens = settings.embedding_max_tokens
        self.device = settings.embedding_device
        self.local_files_only = settings.embedding_local_files_only

        self.batch_size = (
            settings.embedding_batch_size
            if batch_size is None
            else batch_size
        )

        self.use_query_instruction = (
            settings.embedding_use_query_instruction
            if use_query_instruction is None
            else use_query_instruction
        )

        self.query_instruction = (
            settings.embedding_query_instruction
        )

        self.norm_tolerance = (
            settings.embedding_norm_tolerance
        )

        self.tokenizer = (
            get_tokenizer_service()
            if tokenizer is None
            else tokenizer
        )

        self._model = model

        self._model_factory = (
            self._load_model
            if model_factory is None
            else model_factory
        )

        self._lock = RLock()

        self._validate_configuration()

        if self._model is not None:
            self._validate_model(self._model)

    def _validate_configuration(self) -> None:
        """Validate configuration before performing inference."""

        if self.batch_size <= 0:
            raise EmbeddingConfigurationError(
                "Batch size must be greater than zero."
            )

        if self.dimensions <= 0:
            raise EmbeddingConfigurationError(
                "Embedding dimensions must be positive."
            )

        if self.device != "cpu":
            raise EmbeddingConfigurationError(
                "The current embedding service supports CPU only."
            )

        if self.tokenizer.model_name != self.model_name:
            raise EmbeddingConfigurationError(
                "Tokenizer and embedding model names do not match."
            )

        if self.tokenizer.max_tokens != self.max_tokens:
            raise EmbeddingConfigurationError(
                "Tokenizer and embedding token limits do not match."
            )

        if (
            self.use_query_instruction
            and not self.query_instruction.strip()
        ):
            raise EmbeddingConfigurationError(
                "Query instruction cannot be empty when enabled."
            )

    def _load_model(self) -> Any:
        """Load the pretrained model only when first needed."""

        from sentence_transformers import SentenceTransformer

        logger.info(
            "Loading embedding model %s at revision %s",
            self.model_name,
            self.model_revision,
        )

        torch.set_num_threads(
            settings.embedding_torch_threads
        )

        model = SentenceTransformer(
            self.model_name,
            revision=self.model_revision,
            device=self.device,
            local_files_only=self.local_files_only,
            trust_remote_code=False,
        )

        model.float()
        model.eval()

        return model

    def _validate_model(self, model: Any) -> None:
        """Ensure model dimensions and capacity match configuration."""

        actual_dimensions = model.get_embedding_dimension()

        if actual_dimensions != self.dimensions:
            raise EmbeddingConfigurationError(
                f"Expected {self.dimensions} dimensions, "
                f"received {actual_dimensions}."
            )

        if model.max_seq_length < self.max_tokens:
            raise EmbeddingConfigurationError(
                f"Model supports {model.max_seq_length} tokens, "
                f"but configuration requires {self.max_tokens}."
            )

    def _get_model(self) -> Any:
        """Thread-safe lazy initialization."""

        with self._lock:
            if self._model is None:
                try:
                    model = self._model_factory()

                    self._validate_model(model)

                    self._model = model

                    logger.info(
                        "Embedding model loaded successfully."
                    )

                except EmbeddingConfigurationError:
                    raise

                except Exception as exc:
                    logger.exception(
                        "Failed to load embedding model."
                    )

                    raise EmbeddingModelLoadError(
                        "Unable to load the embedding model."
                    ) from exc

            return self._model

    @property
    def is_loaded(self) -> bool:
        """Return whether the model is currently initialized."""

        with self._lock:
            return self._model is not None

    def warmup(self) -> None:
        """Initialize the model and perform a small inference."""

        self.embed_documents(
            ["ScholarRAG embedding warm-up."]
        )

    def _validate_text(
        self,
        text: str,
        index: int,
    ) -> None:
        """Reject invalid or oversized model inputs."""

        if not isinstance(text, str):
            raise EmbeddingInputError(
                f"Input at index {index} must be a string."
            )

        if not text.strip():
            raise EmbeddingInputError(
                f"Input at index {index} cannot be empty."
            )

        token_count = self.tokenizer.count_tokens(
            text,
            add_special_tokens=True,
        )

        if token_count > self.max_tokens:
            raise EmbeddingTokenLimitError(
                f"Input at index {index} contains "
                f"{token_count} tokens; maximum allowed "
                f"is {self.max_tokens}."
            )

    def _validate_embeddings(
        self,
        embeddings: np.ndarray,
        expected_count: int,
    ) -> None:
        """Validate numerical integrity of generated vectors."""

        if not isinstance(embeddings, np.ndarray):
            raise EmbeddingValidationError(
                "Embedding output must be a NumPy array."
            )

        expected_shape = (
            expected_count,
            self.dimensions,
        )

        if embeddings.shape != expected_shape:
            raise EmbeddingValidationError(
                f"Expected embedding shape {expected_shape}, "
                f"received {embeddings.shape}."
            )

        if embeddings.dtype != np.float32:
            raise EmbeddingValidationError(
                f"Expected float32 embeddings, "
                f"received {embeddings.dtype}."
            )

        if not np.isfinite(embeddings).all():
            raise EmbeddingValidationError(
                "Embeddings contain NaN or infinite values."
            )

        norms = np.linalg.norm(
            embeddings,
            axis=1,
        )

        if not np.allclose(
            norms,
            1.0,
            atol=self.norm_tolerance,
            rtol=0.0,
        ):
            raise EmbeddingValidationError(
                "Generated embeddings are not unit normalized."
            )

    def _encode(
        self,
        texts: list[str],
    ) -> np.ndarray:
        """Encode validated text into normalized vectors."""

        for index, text in enumerate(texts):
            self._validate_text(text, index)

        if not texts:
            return np.empty(
                (0, self.dimensions),
                dtype=np.float32,
            )

        model = self._get_model()

        try:
            with self._lock:
                with torch.inference_mode():
                    embeddings = model.encode(
                        texts,
                        prompt="",
                        batch_size=self.batch_size,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                        precision="float32",
                    )

        except Exception as exc:
            logger.exception(
                "Embedding generation failed."
            )

            raise EmbeddingGenerationError(
                "Unable to generate embeddings."
            ) from exc

        self._validate_embeddings(
            embeddings,
            expected_count=len(texts),
        )

        return embeddings

    def embed_documents(
        self,
        texts: list[str],
    ) -> np.ndarray:
        """Generate embeddings without query instructions."""

        if not isinstance(texts, list):
            raise EmbeddingInputError(
                "Documents must be provided as a list."
            )

        return self._encode(texts)

    def embed_queries(
        self,
        queries: list[str],
    ) -> np.ndarray:
        """Generate embeddings for multiple search queries."""

        if not isinstance(queries, list):
            raise EmbeddingInputError(
                "Queries must be provided as a list."
            )

        prepared_queries = []

        for index, query in enumerate(queries):
            if not isinstance(query, str):
                raise EmbeddingInputError(
                    f"Query at index {index} must be a string."
                )

            if not query.strip():
                raise EmbeddingInputError(
                    f"Query at index {index} cannot be empty."
                )

            prepared_query = (
                self.query_instruction + query
                if self.use_query_instruction
                else query
            )

            prepared_queries.append(prepared_query)

        return self._encode(prepared_queries)

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:
        """Generate a single one-dimensional query vector."""

        return self.embed_queries([query])[0]

    def model_info(self) -> dict:
        """Return embedding configuration without loading the model."""

        return {
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "dimensions": self.dimensions,
            "max_tokens": self.max_tokens,
            "device": self.device,
            "batch_size": self.batch_size,
            "local_files_only": self.local_files_only,
            "query_instruction_enabled": (
                self.use_query_instruction
            ),
            "normalized": True,
            "dtype": "float32",
            "is_loaded": self.is_loaded,
        }


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return a cached embedding service instance."""

    return EmbeddingService()
