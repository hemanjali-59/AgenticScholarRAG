
import logging

from functools import lru_cache
from threading import RLock
from time import perf_counter

import numpy as np

from qdrant_client import models

from backend.core.config import settings

from backend.ingestion.schemas import IngestionResult

from backend.indexing.schemas import (
    IndexingMetrics,
    IndexingResult,
)

from backend.indexing.point_builder import PointBuilder

from backend.indexing.exceptions import (
    IndexingConfigurationError,
    IndexingInputError,
    IndexingWriteError,
    IndexingVerificationError,
)

from backend.services.embedding_service import (
    EmbeddingService,
    get_embedding_service,
)

from backend.services.qdrant_service import (
    QdrantService,
    get_qdrant_service,
)

logger = logging.getLogger(__name__)


class VectorIndexingService:
    """Generate and persist document embeddings."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None=None,
        qdrant_service: QdrantService | None=None,
        point_builder: PointBuilder | None=None,
        batch_size: int | None=None,
        verify_writes: bool | None=None,
    ):

        self.embedding_service = (
            get_embedding_service()
            if embedding_service is None
            else embedding_service
        )

        self.qdrant_service = (
            get_qdrant_service()
            if qdrant_service is None
            else qdrant_service
        )

        self.point_builder = (
            PointBuilder(
                tokenizer=self.embedding_service.tokenizer
            )
            if point_builder is None
            else point_builder
        )

        self.batch_size = (
            settings.indexing_batch_size
            if batch_size is None
            else batch_size
        )

        self.verify_writes = (
            settings.indexing_verify_writes
            if verify_writes is None
            else verify_writes
        )

        self.collection_name = (
            self.qdrant_service.collection_name
        )

        self._lock = RLock()

        self._validate_configuration()

    # =================================================
    # Configuration
    # =================================================

    def _validate_configuration(self) -> None:

        if (
            type(self.batch_size) is not int
            or self.batch_size <= 0
        ):
            raise IndexingConfigurationError(
                "Indexing batch size must be "
                "a positive integer."
            )

        if type(self.verify_writes) is not bool:
            raise IndexingConfigurationError(
                "verify_writes must be a boolean."
            )

        components = [
            self.embedding_service,
            self.qdrant_service,
            self.point_builder,
        ]

        for field in (
            "model_name",
            "model_revision",
            "dimensions",
        ):

            values = [
                getattr(component, field)
                for component in components
            ]

            if any(
                value != values[0]
                for value in values[1:]
            ):
                raise IndexingConfigurationError(
                    f"Incompatible component "
                    f"configuration: {field}."
                )

        if (
            self.point_builder.tokenizer
            is not self.embedding_service.tokenizer
        ):
            raise IndexingConfigurationError(
                "PointBuilder and EmbeddingService "
                "must share the same tokenizer."
            )

    # =================================================
    # Document validation
    # =================================================

    def _validate_document(
        self,
        document: IngestionResult,
    ) -> None:

        if not isinstance(document, IngestionResult):
            raise IndexingInputError(
                "Expected an IngestionResult."
            )

        if not document.chunks:
            raise IndexingInputError(
                "Document contains no chunks."
            )

        metadata = document.metadata

        seen_ids = set()

        for index, chunk in enumerate(document.chunks):

            if chunk.document_id != metadata.document_id:
                raise IndexingInputError(
                    "Chunk document identity mismatch."
                )

            if chunk.filename != metadata.filename:
                raise IndexingInputError(
                    "Chunk filename mismatch."
                )

            if not (
                1 <= chunk.page_number
                <= metadata.total_pages
            ):
                raise IndexingInputError(
                    "Chunk page number is invalid."
                )

            if chunk.chunk_index != index:
                raise IndexingInputError(
                    "Chunk indices must be sequential."
                )

            if chunk.chunk_id in seen_ids:
                raise IndexingInputError(
                    "Duplicate chunk ID."
                )

            seen_ids.add(chunk.chunk_id)

            if (
                chunk.embedding_model
                != self.embedding_service.model_name
            ):
                raise IndexingInputError(
                    "Chunk embedding model mismatch."
                )

    # =================================================
    # Batch generation
    # =================================================

    def _iter_batches(
        self,
        points: list[models.PointStruct],
    ):

        for start in range(
            0,
            len(points),
            self.batch_size,
        ):

            yield points[
                start:start + self.batch_size
            ]

    # =================================================
    # Document filters
    # =================================================

    @staticmethod
    def _document_filter(
        document_id: str,
    ) -> models.Filter:

        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(
                        value=document_id
                    ),
                )
            ]
        )

    def count_document_points(
        self,
        document_id: str,
    ) -> int:

        try:
            result = self.qdrant_service.client.count(
                collection_name=self.collection_name,
                count_filter=self._document_filter(
                    document_id
                ),
                exact=True,
            )

            return result.count

        except Exception as exc:
            raise IndexingVerificationError(
                "Could not count stored document points."
            ) from exc

    # =================================================
    # Batched database writes
    # =================================================

    def _write_batch(
        self,
        batch: list[models.PointStruct],
        batch_number: int,
        confirmed_points: int,
    ) -> None:

        try:
            result = self.qdrant_service.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )

        except Exception as exc:
            logger.exception(
                "Qdrant upsert failed for batch %s.",
                batch_number,
            )

            raise IndexingWriteError(
                f"Batch {batch_number} failed. "
                f"Previously confirmed points: "
                f"{confirmed_points}. "
                "The current batch outcome may be unknown."
            ) from exc

        if result.status != models.UpdateStatus.COMPLETED:

            raise IndexingWriteError(
                f"Batch {batch_number} was not "
                f"confirmed completed. "
                f"Status: {result.status}. "
                f"Previously confirmed points: "
                f"{confirmed_points}."
            )

        logger.info(
            "Completed indexing batch %s: %s points.",
            batch_number,
            len(batch),
        )

    # =================================================
    # Read-after-write verification
    # =================================================

    def _verify_batch(
        self,
        batch: list[models.PointStruct],
    ) -> int:

        expected = {
            str(point.id): point
            for point in batch
        }

        try:
            records = self.qdrant_service.client.retrieve(
                collection_name=self.collection_name,
                ids=list(expected),
                with_payload=True,
                with_vectors=True,
            )

        except Exception as exc:
            raise IndexingVerificationError(
                "Could not retrieve written points."
            ) from exc

        actual = {
            str(record.id): record
            for record in records
        }

        if (
            len(records) != len(expected)
            or set(actual) != set(expected)
        ):
            raise IndexingVerificationError(
                "Retrieved point IDs do not match "
                "the expected point IDs."
            )

        for point_id, point in expected.items():

            record = actual[point_id]

            if record.payload != point.payload:
                raise IndexingVerificationError(
                    f"Payload mismatch for {point_id}."
                )

            if not isinstance(record.vector, list):
                raise IndexingVerificationError(
                    f"Missing or invalid dense vector "
                    f"for {point_id}."
                )

            expected_vector = np.asarray(
                point.vector,
                dtype=np.float32,
            )

            stored_vector = np.asarray(
                record.vector,
                dtype=np.float32,
            )

            if (
                stored_vector.shape
                != expected_vector.shape
            ):
                raise IndexingVerificationError(
                    f"Stored vector shape mismatch "
                    f"for {point_id}."
                )

            if not np.isfinite(stored_vector).all():
                raise IndexingVerificationError(
                    f"Non-finite stored vector "
                    f"for {point_id}."
                )

            if not np.allclose(
                expected_vector,
                stored_vector,
                atol=1e-6,
                rtol=1e-5,
            ):
                raise IndexingVerificationError(
                    f"Stored vector mismatch "
                    f"for {point_id}."
                )

        return len(records)

    # =================================================
    # Main indexing operation
    # =================================================

    def index_document(
        self,
        document: IngestionResult,
    ) -> IndexingResult:

        with self._lock:

            start_total = perf_counter()

            self._validate_document(document)

            self.qdrant_service.ensure_collection()

            chunks = list(document.chunks)

            texts = [
                chunk.text
                for chunk in chunks
            ]

            # Generate embeddings from the ordered chunks.

            start = perf_counter()

            vectors = (
                self.embedding_service.embed_documents(
                    texts
                )
            )

            embedding_seconds = (
                perf_counter() - start
            )

            # Construct all points before database writes.

            start = perf_counter()

            points = self.point_builder.build_points(
                chunks,
                vectors,
            )

            construction_seconds = (
                perf_counter() - start
            )

            # Reject stale or incompatible chunk sets.

            existing_count = self.count_document_points(
                document.metadata.document_id
            )

            if existing_count:

                existing_expected_ids = set()

                for batch in self._iter_batches(points):

                    try:
                        records = (
                            self.qdrant_service.client.retrieve(
                                collection_name=(
                                    self.collection_name
                                ),
                                ids=[
                                    point.id
                                    for point in batch
                                ],
                                with_payload=True,
                                with_vectors=False,
                            )
                        )

                    except Exception as exc:
                        raise IndexingVerificationError(
                            "Could not inspect "
                            "existing document points."
                        ) from exc

                    for record in records:

                        if (
                            record.payload is None
                            or record.payload.get(
                                "document_id"
                            )
                            != document.metadata.document_id
                        ):
                            raise IndexingInputError(
                                "Existing point identity "
                                "conflict."
                            )

                        existing_expected_ids.add(
                            str(record.id)
                        )

                if (
                    existing_count
                    != len(existing_expected_ids)
                ):
                    raise IndexingInputError(
                        "Existing document contains "
                        "unexpected or stale chunk IDs. "
                        "Explicit reindexing is required."
                    )

            # Persist and verify each batch.

            points_written = 0

            batches_completed = 0

            verified_points = 0

            database_write_seconds = 0.0

            verification_seconds = 0.0

            for batch_number, batch in enumerate(
                self._iter_batches(points),
                start=1,
            ):

                start = perf_counter()

                self._write_batch(
                    batch=batch,
                    batch_number=batch_number,
                    confirmed_points=points_written,
                )

                database_write_seconds += (
                    perf_counter() - start
                )

                points_written += len(batch)

                batches_completed += 1

                if self.verify_writes:

                    start = perf_counter()

                    verified_points += (
                        self._verify_batch(batch)
                    )

                    verification_seconds += (
                        perf_counter() - start
                    )

            # Verify exact document-level point count.

            start = perf_counter()

            document_point_count = (
                self.count_document_points(
                    document.metadata.document_id
                )
            )

            verification_seconds += (
                perf_counter() - start
            )

            if document_point_count != len(points):

                raise IndexingVerificationError(
                    f"Expected {len(points)} "
                    f"document points, "
                    f"found {document_point_count}."
                )

            total_seconds = (
                perf_counter() - start_total
            )

            metrics = IndexingMetrics(
                embedding_seconds=round(
                    embedding_seconds,
                    6,
                ),
                point_construction_seconds=round(
                    construction_seconds,
                    6,
                ),
                database_write_seconds=round(
                    database_write_seconds,
                    6,
                ),
                verification_seconds=round(
                    verification_seconds,
                    6,
                ),
                total_seconds=round(
                    total_seconds,
                    6,
                ),
                points_per_second=round(
                    len(points) / total_seconds,
                    4,
                ) if total_seconds > 0 else 0.0,
            )

            return IndexingResult(
                document_id=document.metadata.document_id,
                filename=document.metadata.filename,
                collection_name=self.collection_name,
                total_chunks=len(chunks),
                points_written=points_written,
                batches_completed=batches_completed,
                verified_points=verified_points,
                verification_performed=self.verify_writes,
                document_point_count=document_point_count,
                point_ids=[
                    str(point.id)
                    for point in points
                ],
                metrics=metrics,
            )


@lru_cache(maxsize=1)
def get_vector_indexing_service() -> VectorIndexingService:

    return VectorIndexingService()
