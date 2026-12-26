
import math

from functools import lru_cache

from pydantic import ValidationError

from backend.registry.configuration import (
    is_valid_sha256,
)

from backend.registry.models import (
    DocumentManifest,
)

from backend.registry.storage_inspector import (
    DocumentStorageInspection,
    InspectedPoint,
)

from backend.registry.reconciliation_models import (
    StorageComparison,
)

from backend.registry.exceptions import (
    ManifestVerificationInputError,
    ManifestVerificationIntegrityError,
)


class ManifestVerifier:

    """
    Compare expected document manifests with
    actual vector storage inspection evidence.

    This verifier performs no database operations
    and does not authorize duplicate skipping.
    """

    @staticmethod
    def _validate_manifest(manifest):

        if not isinstance(
            manifest,
            DocumentManifest,
        ):

            raise ManifestVerificationInputError(
                "Expected a DocumentManifest."
            )

        try:

            return DocumentManifest.model_validate(
                manifest.model_dump(
                    exclude_computed_fields=True
                )
            )

        except ValidationError as exc:

            raise ManifestVerificationInputError(
                "Invalid document manifest."
            ) from exc

    @staticmethod
    def _validate_inspection(inspection):

        if not isinstance(
            inspection,
            DocumentStorageInspection,
        ):

            raise ManifestVerificationInputError(
                "Expected a DocumentStorageInspection."
            )

        if not is_valid_sha256(
            inspection.document_id
        ):

            raise ManifestVerificationIntegrityError(
                "Invalid inspection document identity."
            )

        if (
            not isinstance(
                inspection.collection_name,
                str,
            )
            or not inspection.collection_name.strip()
        ):

            raise ManifestVerificationIntegrityError(
                "Invalid inspection collection name."
            )

        for count in (
            inspection.count_before,
            inspection.count_after,
        ):

            if type(count) is not int or count < 0:

                raise ManifestVerificationIntegrityError(
                    "Invalid inspection point count."
                )

        if not isinstance(
            inspection.points,
            tuple,
        ):

            raise ManifestVerificationIntegrityError(
                "Inspection points must be a tuple."
            )

        for point in inspection.points:

            if not isinstance(
                point,
                InspectedPoint,
            ):

                raise ManifestVerificationIntegrityError(
                    "Invalid inspected point."
                )

            if not isinstance(point.point_id, str):

                raise ManifestVerificationIntegrityError(
                    "Invalid inspected point identity."
                )

            if (
                type(point.payload_valid) is not bool
                or type(point.vector_valid) is not bool
            ):

                raise ManifestVerificationIntegrityError(
                    "Invalid point validation flags."
                )

            if (
                point.payload_sha256 is not None
                and not is_valid_sha256(
                    point.payload_sha256
                )
            ):

                raise ManifestVerificationIntegrityError(
                    "Invalid stored payload hash."
                )

            if (
                point.payload_valid
                and point.payload_sha256 is None
            ):

                raise ManifestVerificationIntegrityError(
                    "Valid payload requires a hash."
                )

            if point.vector_valid:

                if (
                    type(point.vector_dimensions) is not int
                    or point.vector_dimensions < 1
                    or type(point.vector_norm)
                    not in (int, float)
                    or not math.isfinite(point.vector_norm)
                    or not math.isclose(
                        point.vector_norm,
                        1.0,
                        rel_tol=0,
                        abs_tol=1e-5,
                    )
                ):

                    raise ManifestVerificationIntegrityError(
                        "Invalid vector validation evidence."
                    )

        if not inspection.inspection_complete:

            raise ManifestVerificationIntegrityError(
                "Storage inspection is incomplete."
            )

        return inspection

    def verify(
        self,
        manifest,
        inspection,
        expected_collection_name,
    ) -> StorageComparison:

        manifest = self._validate_manifest(
            manifest
        )

        inspection = self._validate_inspection(
            inspection
        )

        if (
            not isinstance(
                expected_collection_name,
                str,
            )
            or not expected_collection_name.strip()
        ):

            raise ManifestVerificationInputError(
                "Expected collection name is required."
            )

        if (
            manifest.document_id
            != inspection.document_id
        ):

            raise ManifestVerificationIntegrityError(
                "Manifest and inspection document "
                "identities do not match."
            )

        if (
            inspection.collection_name
            != expected_collection_name
        ):

            raise ManifestVerificationIntegrityError(
                "Inspection collection does not match "
                "the expected collection."
            )

        expected = {
            entry.chunk_id: entry
            for entry in manifest.entries
        }

        actual = {
            point.point_id: point
            for point in inspection.points
        }

        matching_ids = (
            set(expected) & set(actual)
        )

        payload_mismatches = []

        for point_id in sorted(matching_ids):

            expected_entry = expected[point_id]

            actual_point = actual[point_id]

            if (
                not actual_point.payload_valid
                or actual_point.payload_sha256
                != expected_entry.payload_sha256
            ):

                payload_mismatches.append(
                    point_id
                )

        invalid_vectors = [
            point_id
            for point_id, point in actual.items()
            if not point.vector_valid
        ]

        try:

            return StorageComparison(
                expected_point_ids=tuple(
                    sorted(expected)
                ),
                actual_point_ids=tuple(
                    sorted(actual)
                ),
                payload_mismatch_ids=tuple(
                    sorted(payload_mismatches)
                ),
                invalid_vector_ids=tuple(
                    sorted(invalid_vectors)
                ),
                payloads_verified=True,
                vectors_verified=True,
                inspection_complete=True,
            )

        except ValidationError as exc:

            raise ManifestVerificationIntegrityError(
                "Invalid storage comparison evidence."
            ) from exc


@lru_cache(maxsize=1)
def get_manifest_verifier():

    return ManifestVerifier()
