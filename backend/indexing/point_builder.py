
import numpy as np

from pydantic import ValidationError
from qdrant_client import models

from backend.core.config import settings

from backend.ingestion.schemas import DocumentChunk

from backend.indexing.schemas import ChunkPayload

from backend.indexing.exceptions import (
    IndexingConfigurationError,
    IndexingInputError,
    PointConstructionError,
    VectorValidationError,
    PayloadValidationError,
)

from backend.services.tokenizer_service import (
    TokenizerService,
    get_tokenizer_service,
)


class PointBuilder:
    """Convert validated chunks and vectors into Qdrant points."""

    def __init__(
        self,
        tokenizer: TokenizerService | None=None,
    ):
        self.dimensions = (
            settings.embedding_dimensions
        )

        self.model_name = (
            settings.embedding_model_name
        )

        self.model_revision = (
            settings.embedding_model_revision
        )

        self.norm_tolerance = (
            settings.embedding_norm_tolerance
        )

        self.payload_schema_version = (
            settings.indexing_payload_schema_version
        )

        self.tokenizer = (
            get_tokenizer_service()
            if tokenizer is None
            else tokenizer
        )

        self._validate_configuration()

    # -------------------------------------------------
    # Configuration
    # -------------------------------------------------

    def _validate_configuration(self) -> None:

        if self.dimensions <= 0:
            raise IndexingConfigurationError(
                "Embedding dimensions must be positive."
            )

        if self.norm_tolerance <= 0:
            raise IndexingConfigurationError(
                "Norm tolerance must be positive."
            )

        if not self.model_name.strip():
            raise IndexingConfigurationError(
                "Embedding model cannot be blank."
            )

        if not self.model_revision.strip():
            raise IndexingConfigurationError(
                "Embedding revision cannot be blank."
            )

        if not self.payload_schema_version.strip():
            raise IndexingConfigurationError(
                "Payload schema version cannot be blank."
            )

        if self.tokenizer.model_name != self.model_name:
            raise IndexingConfigurationError(
                "Tokenizer model does not match "
                "the embedding model."
            )

        if (
            self.tokenizer.max_tokens
            != settings.embedding_max_tokens
        ):
            raise IndexingConfigurationError(
                "Tokenizer capacity does not match "
                "the embedding configuration."
            )

    # -------------------------------------------------
    # Chunk validation
    # -------------------------------------------------

    def _validate_chunks(
        self,
        chunks: list[DocumentChunk],
    ) -> None:

        if not isinstance(chunks, list):
            raise IndexingInputError(
                "Chunks must be provided as a list."
            )

        if not chunks:
            raise IndexingInputError(
                "Cannot build points from an empty list."
            )

        seen_ids = set()

        for index, chunk in enumerate(chunks):

            if not isinstance(chunk, DocumentChunk):
                raise IndexingInputError(
                    f"Invalid chunk at position {index}."
                )

            if chunk.chunk_id in seen_ids:
                raise IndexingInputError(
                    f"Duplicate chunk ID: {chunk.chunk_id}"
                )

            seen_ids.add(chunk.chunk_id)

            if chunk.embedding_model != self.model_name:
                raise IndexingInputError(
                    f"Embedding model mismatch "
                    f"for chunk {chunk.chunk_id}."
                )

            if not chunk.text.strip():
                raise IndexingInputError(
                    f"Blank chunk: {chunk.chunk_id}"
                )

            if not chunk.original_text:
                raise IndexingInputError(
                    f"Missing original text "
                    f"for chunk {chunk.chunk_id}."
                )

            actual_tokens = (
                self.tokenizer.count_tokens(
                    chunk.text
                )
            )

            if actual_tokens != chunk.token_count:
                raise IndexingInputError(
                    f"Incorrect token count "
                    f"for chunk {chunk.chunk_id}."
                )

            actual_original_tokens = (
                self.tokenizer.count_tokens(
                    chunk.original_text
                )
            )

            if (
                actual_original_tokens
                != chunk.original_token_count
            ):
                raise IndexingInputError(
                    f"Incorrect original token count "
                    f"for chunk {chunk.chunk_id}."
                )

            actual_overlap_tokens = (
                self.tokenizer.count_tokens(
                    chunk.overlap_text
                )
            )

            if (
                actual_overlap_tokens
                != chunk.overlap_token_count
            ):
                raise IndexingInputError(
                    f"Incorrect overlap token count "
                    f"for chunk {chunk.chunk_id}."
                )

            if not self.tokenizer.fits_model(chunk.text):
                raise IndexingInputError(
                    f"Chunk exceeds model capacity: "
                    f"{chunk.chunk_id}"
                )

    # -------------------------------------------------
    # Embedding matrix validation
    # -------------------------------------------------

    def _validate_vectors(
        self,
        vectors: np.ndarray,
        expected_count: int,
    ) -> None:

        if not isinstance(vectors, np.ndarray):
            raise VectorValidationError(
                "Embeddings must be a NumPy array."
            )

        expected_shape = (
            expected_count,
            self.dimensions,
        )

        if vectors.shape != expected_shape:
            raise VectorValidationError(
                f"Expected embedding shape "
                f"{expected_shape}, "
                f"received {vectors.shape}."
            )

        if vectors.dtype != np.float32:
            raise VectorValidationError(
                f"Expected float32 embeddings, "
                f"received {vectors.dtype}."
            )

        if not np.isfinite(vectors).all():
            raise VectorValidationError(
                "Embeddings contain NaN or infinity."
            )

        norms = np.linalg.norm(
            vectors,
            axis=1,
        )

        if not np.allclose(
            norms,
            1.0,
            atol=self.norm_tolerance,
            rtol=0,
        ):
            raise VectorValidationError(
                "Embeddings are not L2 normalized."
            )

    # -------------------------------------------------
    # Payload construction
    # -------------------------------------------------

    def build_payload(
        self,
        chunk: DocumentChunk,
    ) -> ChunkPayload:

        try:
            return ChunkPayload(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                segment_index=chunk.segment_index,
                chunk_index=chunk.chunk_index,
                section_title=chunk.section_title,
                section_path=list(chunk.section_path),
                citation_label=chunk.citation_label,
                text=chunk.text,
                original_text=chunk.original_text,
                overlap_text=chunk.overlap_text,
                previous_chunk_id=(
                    chunk.previous_chunk_id
                ),
                token_count=chunk.token_count,
                original_token_count=(
                    chunk.original_token_count
                ),
                overlap_token_count=(
                    chunk.overlap_token_count
                ),
                embedding_model=self.model_name,
                embedding_model_revision=(
                    self.model_revision
                ),
                embedding_dimensions=self.dimensions,
                embedding_normalized=True,
                embedding_dtype="float32",
                chunking_version=chunk.chunking_version,
                payload_schema_version=(
                    self.payload_schema_version
                ),
            )

        except ValidationError as exc:
            raise PayloadValidationError(
                f"Invalid payload for chunk "
                f"{chunk.chunk_id}."
            ) from exc

    # -------------------------------------------------
    # Point construction
    # -------------------------------------------------

    def build_points(
        self,
        chunks: list[DocumentChunk],
        vectors: np.ndarray,
    ) -> list[models.PointStruct]:

        self._validate_chunks(chunks)

        self._validate_vectors(
            vectors,
            expected_count=len(chunks),
        )

        points = []

        for chunk, vector in zip(
            chunks,
            vectors,
            strict=True,
        ):

            payload = self.build_payload(chunk)

            try:
                point = models.PointStruct(
                    id=chunk.chunk_id,
                    vector=vector.tolist(),
                    payload=payload.model_dump(
                        mode="json"
                    ),
                )

            except ValidationError as exc:
                raise PointConstructionError(
                    f"Could not construct point "
                    f"{chunk.chunk_id}."
                ) from exc

            points.append(point)

        return points
