
import math

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from uuid import UUID

import numpy as np

from qdrant_client import models

from backend.core.config import settings

from backend.services.qdrant_service import (
    get_qdrant_service,
)

from backend.registry.configuration import (
    is_valid_sha256,
    canonical_json_bytes,
    sha256_json,
)

from backend.registry.exceptions import (
    StorageInspectionInputError,
    StorageInspectionUnavailableError,
    StorageInspectionIntegrityError,
    StorageInspectionLimitError,
)


@dataclass(frozen=True, slots=True)
class InspectedPoint:

    point_id: str

    payload_sha256: str | None

    payload_valid: bool

    vector_valid: bool

    vector_dimensions: int

    vector_norm: float | None

    payload_error: str | None = None

    vector_error: str | None = None


@dataclass(frozen=True, slots=True)
class DocumentStorageInspection:

    document_id: str

    collection_name: str

    count_before: int

    count_after: int

    points: tuple[InspectedPoint, ...]

    scroll_requests: int

    collection_validation_ms: float

    storage_inspection_ms: float

    total_ms: float

    @property
    def point_ids(self):

        return tuple(
            point.point_id
            for point in self.points
        )

    @property
    def actual_count(self):

        return len(self.points)

    @property
    def invalid_payload_ids(self):

        return tuple(
            point.point_id
            for point in self.points
            if not point.payload_valid
        )

    @property
    def invalid_vector_ids(self):

        return tuple(
            point.point_id
            for point in self.points
            if not point.vector_valid
        )

    @property
    def inspection_complete(self):

        return (
            self.count_before
            == self.count_after
            == self.actual_count
            and len(set(self.point_ids))
            == self.actual_count
        )


class QdrantStorageInspector:

    """
    Read-only inspection of document points.

    Does not create collections, modify vectors,
    repair payloads, or authorize duplicate skipping.
    """

    def __init__(
        self,
        qdrant_service=None,
        page_size=32,
        max_points=50000,
        norm_tolerance=1e-5,
    ):

        self.qdrant_service = (
            qdrant_service
            if qdrant_service is not None
            else get_qdrant_service()
        )

        self.client = self.qdrant_service.client

        self.collection_name = (
            self.qdrant_service.collection_name
        )

        self.dimensions = (
            self.qdrant_service.dimensions
        )

        self.page_size = page_size

        self.max_points = max_points

        self.norm_tolerance = norm_tolerance

        self._validate_configuration()

    def _validate_configuration(self):

        if (
            type(self.page_size) is not int
            or not 1 <= self.page_size <= 1000
        ):

            raise StorageInspectionInputError(
                "Page size must be between 1 and 1000."
            )

        if (
            type(self.max_points) is not int
            or self.max_points < 1
        ):

            raise StorageInspectionInputError(
                "Maximum points must be positive."
            )

        if (
            isinstance(self.norm_tolerance, bool)
            or not isinstance(
                self.norm_tolerance,
                (int, float),
            )
            or not math.isfinite(
                self.norm_tolerance
            )
            or not 0 < self.norm_tolerance < 1
        ):

            raise StorageInspectionInputError(
                "Invalid vector norm tolerance."
            )

        if (
            type(self.dimensions) is not int
            or self.dimensions < 1
        ):

            raise StorageInspectionInputError(
                "Invalid embedding dimensions."
            )

    @staticmethod
    def _validate_document_id(document_id):

        if not is_valid_sha256(document_id):

            raise StorageInspectionInputError(
                "Document ID must be a lowercase "
                "SHA256 fingerprint."
            )

    @staticmethod
    def _document_filter(document_id):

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

    @staticmethod
    def _validate_point_id(point_id):

        if not isinstance(point_id, str):

            raise StorageInspectionIntegrityError(
                "Expected a UUID string point ID."
            )

        try:

            parsed = UUID(point_id)

        except (ValueError, TypeError) as exc:

            raise StorageInspectionIntegrityError(
                "Invalid stored point UUID."
            ) from exc

        if (
            str(parsed) != point_id
            or parsed.version != 5
        ):

            raise StorageInspectionIntegrityError(
                "Expected a canonical UUIDv5 point ID."
            )

        return point_id

    def _count_points(self, document_filter):

        try:

            response = self.client.count(
                collection_name=self.collection_name,
                count_filter=document_filter,
                exact=True,
            )

        except Exception as exc:

            raise StorageInspectionUnavailableError(
                "Unable to count document points."
            ) from exc

        count = response.count

        if (
            type(count) is not int
            or count < 0
        ):

            raise StorageInspectionIntegrityError(
                "Invalid point count returned."
            )

        if count > self.max_points:

            raise StorageInspectionLimitError(
                f"Document contains {count} points; "
                f"inspection limit is {self.max_points}."
            )

        return count

    def _inspect_payload(
        self,
        payload,
        point_id,
        document_id,
    ):

        if not isinstance(payload, dict):

            return (
                None,
                False,
                "Payload is missing or invalid.",
            )

        try:

            payload_hash = sha256_json(payload)

        except Exception:

            return (
                None,
                False,
                "Payload cannot be canonically serialized.",
            )

        if payload.get("document_id") != document_id:

            return (
                payload_hash,
                False,
                "Payload document identity mismatch.",
            )

        if payload.get("chunk_id") != point_id:

            return (
                payload_hash,
                False,
                "Payload chunk identity mismatch.",
            )

        return (
            payload_hash,
            True,
            None,
        )

    def _inspect_vector(self, vector):

        if not isinstance(vector, list):

            return (
                False,
                0,
                None,
                "Expected an unnamed dense vector.",
            )

        dimensions = len(vector)

        if dimensions != self.dimensions:

            return (
                False,
                dimensions,
                None,
                "Vector dimensions do not match.",
            )

        if any(
            type(value) not in (int, float)
            for value in vector
        ):

            return (
                False,
                dimensions,
                None,
                "Vector contains non-numeric values.",
            )

        try:

            array = np.asarray(
                vector,
                dtype=np.float64,
            )

        except (
            ValueError,
            TypeError,
            OverflowError,
        ):

            return (
                False,
                dimensions,
                None,
                "Vector conversion failed.",
            )

        if not np.isfinite(array).all():

            return (
                False,
                dimensions,
                None,
                "Vector contains non-finite values.",
            )

        norm = float(
            np.linalg.norm(array)
        )

        if not math.isfinite(norm):

            return (
                False,
                dimensions,
                None,
                "Vector norm is non-finite.",
            )

        if not math.isclose(
            norm,
            1.0,
            rel_tol=0,
            abs_tol=self.norm_tolerance,
        ):

            return (
                False,
                dimensions,
                norm,
                "Vector is not L2 normalized.",
            )

        return (
            True,
            dimensions,
            norm,
            None,
        )

    def _inspect_point(
        self,
        point,
        document_id,
    ):

        point_id = self._validate_point_id(
            point.id
        )

        (
            payload_hash,
            payload_valid,
            payload_error,
        ) = self._inspect_payload(
            point.payload,
            point_id,
            document_id,
        )

        (
            vector_valid,
            dimensions,
            norm,
            vector_error,
        ) = self._inspect_vector(
            point.vector
        )

        return InspectedPoint(
            point_id=point_id,
            payload_sha256=payload_hash,
            payload_valid=payload_valid,
            vector_valid=vector_valid,
            vector_dimensions=dimensions,
            vector_norm=norm,
            payload_error=payload_error,
            vector_error=vector_error,
        )

    def inspect_document(
        self,
        document_id,
    ) -> DocumentStorageInspection:

        self._validate_document_id(
            document_id
        )

        total_started = perf_counter()

        started = perf_counter()

        # Read-only validation.
        # Do not call ensure_collection(), because
        # that method can create a missing collection.

        self.qdrant_service.validate_collection()

        collection_validation_ms = (
            perf_counter() - started
        ) * 1000

        started = perf_counter()

        document_filter = self._document_filter(
            document_id
        )

        count_before = self._count_points(
            document_filter
        )

        inspected = {}

        seen_offsets = set()

        offset = None

        scroll_requests = 0

        while True:

            try:

                records, next_offset = (
                    self.client.scroll(
                        collection_name=(
                            self.collection_name
                        ),
                        scroll_filter=document_filter,
                        limit=self.page_size,
                        offset=offset,
                        with_payload=True,
                        with_vectors=True,
                    )
                )

            except Exception as exc:

                raise StorageInspectionUnavailableError(
                    "Unable to scroll document points."
                ) from exc

            scroll_requests += 1

            for record in records:

                point = self._inspect_point(
                    record,
                    document_id,
                )

                if point.point_id in inspected:

                    raise StorageInspectionIntegrityError(
                        "Duplicate point returned "
                        "during pagination."
                    )

                inspected[point.point_id] = point

                if len(inspected) > self.max_points:

                    raise StorageInspectionLimitError(
                        "Inspection point limit exceeded."
                    )

            if next_offset is None:

                break

            if not records:

                raise StorageInspectionIntegrityError(
                    "Empty page returned with "
                    "a continuation offset."
                )

            offset_key = (
                type(next_offset).__name__,
                str(next_offset),
            )

            if offset_key in seen_offsets:

                raise StorageInspectionIntegrityError(
                    "Repeated pagination offset."
                )

            seen_offsets.add(offset_key)

            offset = next_offset

        count_after = self._count_points(
            document_filter
        )

        if not (
            count_before
            == count_after
            == len(inspected)
        ):

            raise StorageInspectionIntegrityError(
                "Storage count changed or pagination "
                "returned an inconsistent point count."
            )

        storage_inspection_ms = (
            perf_counter() - started
        ) * 1000

        points = tuple(
            inspected[point_id]
            for point_id in sorted(inspected)
        )

        return DocumentStorageInspection(
            document_id=document_id,
            collection_name=self.collection_name,
            count_before=count_before,
            count_after=count_after,
            points=points,
            scroll_requests=scroll_requests,
            collection_validation_ms=round(
                collection_validation_ms, 6
            ),
            storage_inspection_ms=round(
                storage_inspection_ms, 6
            ),
            total_ms=round(
                (
                    perf_counter()
                    -total_started
                ) * 1000,
                6,
            ),
        )


@lru_cache(maxsize=1)
def get_qdrant_storage_inspector():

    return QdrantStorageInspector()
