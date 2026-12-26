
from functools import lru_cache

from backend.registry.configuration import (
    is_valid_sha256,
)

from backend.registry.reconciliation_models import (
    ReconciliationStatus,
    RecoveryAction,
    ReconciliationResult,
    ReconciliationMetrics,
    StorageComparison,
)


class ReconciliationDecisionPolicy:

    """
    Deterministic reconciliation decision policy.

    This class interprets evidence without performing
    database operations or authorizing recovery.
    """

    def decide(
        self,
        *,
        document_id: str,
        collection_name: str,
        registry_status: str | None=None,
        registry_available: bool=False,
        storage_available: bool=False,
        configuration_matches: bool | None=None,
        collection_compatible: bool | None=None,
        manifest_present: bool=False,
        actual_point_count: int | None=None,
        comparison: StorageComparison | None=None,
        registry_inconsistent: bool=False,
        storage_inconsistent: bool=False,
        warnings: tuple[str, ...]=(),
        metrics: ReconciliationMetrics | None=None,
    ) -> ReconciliationResult:

        S = ReconciliationStatus
        A = RecoveryAction

        if not is_valid_sha256(document_id):
            raise ValueError(
                "Invalid document identity."
            )

        if (
            not isinstance(collection_name, str)
            or not collection_name.strip()
        ):
            raise ValueError(
                "Invalid collection name."
            )

        registry_status = getattr(
            registry_status,
            "value",
            registry_status,
        )

        if registry_status not in (
            None,
            "pending",
            "indexing",
            "indexed",
            "failed",
        ):
            raise ValueError(
                "Unknown registry status."
            )

        for value in (
            registry_available,
            storage_available,
            manifest_present,
            registry_inconsistent,
            storage_inconsistent,
        ):
            if type(value) is not bool:
                raise ValueError(
                    "Evidence flags must be boolean."
                )

        for value in (
            configuration_matches,
            collection_compatible,
        ):
            if (
                value is not None
                and type(value) is not bool
            ):
                raise ValueError(
                    "Compatibility flags must be "
                    "boolean or None."
                )

        if actual_point_count is not None:
            if (
                type(actual_point_count) is not int
                or actual_point_count < 0
            ):
                raise ValueError(
                    "Invalid actual point count."
                )

        if comparison is not None:

            if not isinstance(
                comparison,
                StorageComparison,
            ):
                raise TypeError(
                    "Expected StorageComparison."
                )

            comparison = (
                StorageComparison.model_validate(
                    comparison.model_dump(
                        exclude_computed_fields=True
                    )
                )
            )

            if (
                actual_point_count is not None
                and actual_point_count
                != comparison.actual_count
            ):
                raise ValueError(
                    "Conflicting actual point counts."
                )

            actual_point_count = (
                comparison.actual_count
            )

        def result(status, action, reason):

            return ReconciliationResult(
                document_id=document_id,
                collection_name=collection_name,
                status=status,
                recovery_action=action,
                registry_status=registry_status,
                registry_available=registry_available,
                storage_available=storage_available,
                configuration_matches=(
                    configuration_matches
                ),
                collection_compatible=(
                    collection_compatible
                ),
                comparison=comparison,
                reason=reason,
                warnings=warnings,
                metrics=(
                    metrics
                    if metrics is not None
                    else ReconciliationMetrics()
                ),
            )

        # 1. Registry availability.

        if not registry_available:

            return result(
                S.REGISTRY_UNAVAILABLE,
                A.RETRY_VERIFICATION,
                "Registry evidence is unavailable.",
            )

        # 2. Registry integrity.

        if registry_inconsistent:

            return result(
                S.REGISTRY_INCONSISTENT,
                A.MANUAL_REVIEW,
                "Registry integrity checks failed.",
            )

        # 3. Protect active indexing attempts.

        if registry_status == "indexing":

            return result(
                S.INDEXING_IN_PROGRESS,
                A.WAIT_FOR_INDEXING,
                "An indexing attempt is active. "
                "Automatic takeover is prohibited.",
            )

        # 4. Processing configuration compatibility.

        if registry_status is not None:

            if configuration_matches is False:

                return result(
                    S.CONFIGURATION_MISMATCH,
                    A.REINDEX_REQUIRED,
                    "Stored processing configuration "
                    "differs from the active configuration.",
                )

            if configuration_matches is not True:

                return result(
                    S.REGISTRY_INCONSISTENT,
                    A.RETRY_VERIFICATION,
                    "Configuration compatibility "
                    "has not been established.",
                )

        # 5. Storage availability.

        if not storage_available:

            return result(
                S.STORAGE_UNAVAILABLE,
                A.RETRY_VERIFICATION,
                "Vector storage is unavailable.",
            )

        # 6. Collection compatibility.

        if collection_compatible is False:

            return result(
                S.STORAGE_INCONSISTENT,
                A.MANUAL_REVIEW,
                "Vector collection is incompatible.",
            )

        if collection_compatible is not True:

            return result(
                S.STORAGE_INCONSISTENT,
                A.RETRY_VERIFICATION,
                "Collection compatibility "
                "has not been established.",
            )

        # 7. Storage evidence integrity.

        if storage_inconsistent:

            return result(
                S.STORAGE_INCONSISTENT,
                A.MANUAL_REVIEW,
                "Storage integrity checks failed.",
            )

        if actual_point_count is None:

            return result(
                S.STORAGE_INCONSISTENT,
                A.RETRY_VERIFICATION,
                "Actual point count is unknown.",
            )

        if (
            comparison is not None
            and not comparison.inspection_complete
        ):

            return result(
                S.STORAGE_INCONSISTENT,
                A.RETRY_VERIFICATION,
                "Storage inspection is incomplete.",
            )

        # 8. Unregistered documents.

        if registry_status is None:

            if manifest_present or comparison is not None:

                return result(
                    S.REGISTRY_INCONSISTENT,
                    A.MANUAL_REVIEW,
                    "Manifest evidence exists without "
                    "a registered document.",
                )

            if actual_point_count > 0:

                return result(
                    S.ORPHANED_POINTS,
                    A.MANUAL_REVIEW,
                    "Stored points exist without "
                    "a registry record.",
                )

            return result(
                S.NOT_REGISTERED,
                A.REGISTER_AND_INDEX,
                "Document is not registered and "
                "has no stored points.",
            )

        # 9. Pending documents.

        if registry_status == "pending":

            if manifest_present or comparison is not None:

                return result(
                    S.REGISTRY_INCONSISTENT,
                    A.MANUAL_REVIEW,
                    "Pending document unexpectedly "
                    "contains manifest evidence.",
                )

            if actual_point_count > 0:

                return result(
                    S.UNEXPECTED_POINTS,
                    A.MANUAL_REVIEW,
                    "Pending document already "
                    "contains stored points.",
                )

            return result(
                S.NOT_INDEXED,
                A.REGISTER_AND_INDEX,
                "Registered document is awaiting "
                "its first indexing attempt.",
            )

        # 10. Missing manifests.

        if not manifest_present:

            if comparison is not None:

                return result(
                    S.REGISTRY_INCONSISTENT,
                    A.MANUAL_REVIEW,
                    "Comparison exists without "
                    "an expected manifest.",
                )

            if (
                registry_status == "failed"
                and actual_point_count == 0
            ):

                return result(
                    S.NOT_INDEXED,
                    A.CONTROLLED_RETRY,
                    "Previous attempt failed without "
                    "leaving stored points.",
                )

            return result(
                S.MANIFEST_MISSING,
                A.MANUAL_REVIEW,
                "Expected document manifest is missing.",
            )

        # 11. Require complete comparison evidence.

        if comparison is None:

            return result(
                S.STORAGE_INCONSISTENT,
                A.RETRY_VERIFICATION,
                "Manifest comparison is unavailable.",
            )

        if (
            not comparison.payloads_verified
            or not comparison.vectors_verified
        ):

            return result(
                S.STORAGE_INCONSISTENT,
                A.RETRY_VERIFICATION,
                "Payload or vector verification "
                "is incomplete.",
            )

        if comparison.expected_count == 0:

            return result(
                S.REGISTRY_INCONSISTENT,
                A.MANUAL_REVIEW,
                "Expected manifest contains no points.",
            )

        # 12. Classify storage discrepancies.

        discrepancies = []

        if comparison.missing_point_ids:
            discrepancies.append(
                S.MISSING_POINTS
            )

        if comparison.unexpected_point_ids:
            discrepancies.append(
                S.UNEXPECTED_POINTS
            )

        if comparison.payload_mismatch_ids:
            discrepancies.append(
                S.PAYLOAD_MISMATCH
            )

        if comparison.invalid_vector_ids:
            discrepancies.append(
                S.INVALID_VECTORS
            )

        if len(discrepancies) > 1:

            return result(
                S.MULTIPLE_INCONSISTENCIES,
                A.MANUAL_REVIEW,
                "Multiple storage discrepancies: "
                +", ".join(
                    item.value
                    for item in discrepancies
                ),
            )

        if discrepancies:

            status = discrepancies[0]

            actions = {
                S.MISSING_POINTS:
                    A.CONTROLLED_RETRY,
                S.UNEXPECTED_POINTS:
                    A.MANUAL_REVIEW,
                S.PAYLOAD_MISMATCH:
                    A.REINDEX_REQUIRED,
                S.INVALID_VECTORS:
                    A.REINDEX_REQUIRED,
            }

            return result(
                status,
                actions[status],
                "Storage discrepancy detected: "
                +status.value,
            )

        # 13. Successful storage verification.

        if comparison.is_consistent:

            if registry_status == "indexed":

                return result(
                    S.CONSISTENT,
                    A.NONE,
                    "Registry and vector storage "
                    "passed consistency verification.",
                )

            if registry_status == "failed":

                return result(
                    S.NOT_INDEXED,
                    A.CONTROLLED_RETRY,
                    "Storage is consistent but the "
                    "registry records a failed attempt. "
                    "Controlled recovery is required.",
                )

        # 14. Fail-closed fallback.

        return result(
            S.STORAGE_INCONSISTENT,
            A.MANUAL_REVIEW,
            "Evidence does not establish a "
            "supported consistent state.",
        )


@lru_cache(maxsize=1)
def get_reconciliation_decision_policy():

    return ReconciliationDecisionPolicy()
