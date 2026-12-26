
from enum import Enum
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)


class ReconciliationStatus(str, Enum):

    CONSISTENT = "consistent"

    NOT_REGISTERED = "not_registered"

    NOT_INDEXED = "not_indexed"

    INDEXING_IN_PROGRESS = "indexing_in_progress"

    MANIFEST_MISSING = "manifest_missing"

    MISSING_POINTS = "missing_points"

    UNEXPECTED_POINTS = "unexpected_points"

    PAYLOAD_MISMATCH = "payload_mismatch"

    INVALID_VECTORS = "invalid_vectors"

    ORPHANED_POINTS = "orphaned_points"

    CONFIGURATION_MISMATCH = "configuration_mismatch"

    STORAGE_UNAVAILABLE = "storage_unavailable"

    REGISTRY_UNAVAILABLE = "registry_unavailable"

    REGISTRY_INCONSISTENT = "registry_inconsistent"

    STORAGE_INCONSISTENT = "storage_inconsistent"

    MULTIPLE_INCONSISTENCIES = "multiple_inconsistencies"


class RecoveryAction(str, Enum):

    NONE = "none"

    REGISTER_AND_INDEX = "register_and_index"

    WAIT_FOR_INDEXING = "wait_for_indexing"

    CONTROLLED_RETRY = "controlled_retry"

    REINDEX_REQUIRED = "reindex_required"

    MANUAL_REVIEW = "manual_review"

    RETRY_VERIFICATION = "retry_verification"


class ReconciliationModel(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )


def validate_point_ids(values):

    if len(values) != len(set(values)):

        raise ValueError(
            "Point IDs must be unique."
        )

    for value in values:

        try:

            parsed = UUID(value)

        except (ValueError, TypeError) as exc:

            raise ValueError(
                "Invalid point UUID."
            ) from exc

        if str(parsed) != value:

            raise ValueError(
                "Point UUID must use canonical format."
            )

    return values


class ReconciliationMetrics(ReconciliationModel):

    registry_lookup_ms: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
    )

    collection_validation_ms: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
    )

    storage_inspection_ms: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
    )

    manifest_comparison_ms: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
    )

    total_ms: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
    )


class StorageComparison(ReconciliationModel):

    expected_point_ids: tuple[str, ...] = ()

    actual_point_ids: tuple[str, ...] = ()

    payload_mismatch_ids: tuple[str, ...] = ()

    invalid_vector_ids: tuple[str, ...] = ()

    payloads_verified: bool = False

    vectors_verified: bool = False

    inspection_complete: bool = False

    @field_validator(
        "expected_point_ids",
        "actual_point_ids",
        "payload_mismatch_ids",
        "invalid_vector_ids",
    )
    @classmethod
    def validate_ids(cls, values):

        return validate_point_ids(values)

    @computed_field
    @property
    def expected_count(self) -> int:

        return len(self.expected_point_ids)

    @computed_field
    @property
    def actual_count(self) -> int:

        return len(self.actual_point_ids)

    @computed_field
    @property
    def missing_point_ids(self) -> tuple[str, ...]:

        return tuple(
            sorted(
                set(self.expected_point_ids)
                -set(self.actual_point_ids)
            )
        )

    @computed_field
    @property
    def unexpected_point_ids(self) -> tuple[str, ...]:

        return tuple(
            sorted(
                set(self.actual_point_ids)
                -set(self.expected_point_ids)
            )
        )

    @computed_field
    @property
    def matching_point_count(self) -> int:

        return len(
            set(self.expected_point_ids)
            & set(self.actual_point_ids)
        )

    @computed_field
    @property
    def payload_mismatch_count(self) -> int:

        return len(self.payload_mismatch_ids)

    @computed_field
    @property
    def invalid_vector_count(self) -> int:

        return len(self.invalid_vector_ids)

    @computed_field
    @property
    def is_consistent(self) -> bool:

        return (
            self.inspection_complete
            and self.payloads_verified
            and self.vectors_verified
            and self.expected_count > 0
            and not self.missing_point_ids
            and not self.unexpected_point_ids
            and not self.payload_mismatch_ids
            and not self.invalid_vector_ids
        )

    @model_validator(mode="after")
    def validate_comparison(self):

        matching_ids = (
            set(self.expected_point_ids)
            & set(self.actual_point_ids)
        )

        if not set(
            self.payload_mismatch_ids
        ).issubset(matching_ids):

            raise ValueError(
                "Payload mismatches must refer to "
                "matching stored points."
            )

        if not set(
            self.invalid_vector_ids
        ).issubset(set(self.actual_point_ids)):

            raise ValueError(
                "Invalid vectors must refer to "
                "actual stored points."
            )

        if (
            self.payloads_verified
            or self.vectors_verified
        ) and not self.inspection_complete:

            raise ValueError(
                "Verification requires a complete "
                "storage inspection."
            )

        return self


class ReconciliationResult(ReconciliationModel):

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    collection_name: str = Field(
        min_length=1
    )

    status: ReconciliationStatus

    recovery_action: RecoveryAction

    registry_status: str | None = None

    registry_available: bool

    storage_available: bool

    configuration_matches: bool | None = None

    collection_compatible: bool | None = None

    comparison: StorageComparison | None = None

    reason: str = Field(
        min_length=1
    )

    warnings: tuple[str, ...] = ()

    metrics: ReconciliationMetrics = Field(
        default_factory=ReconciliationMetrics
    )

    @computed_field
    @property
    def verification_passed(self) -> bool:

        return (
            self.status
            == ReconciliationStatus.CONSISTENT
            and self.registry_available
            and self.storage_available
            and self.registry_status == "indexed"
            and self.configuration_matches is True
            and self.collection_compatible is True
            and self.comparison is not None
            and self.comparison.is_consistent
            and self.recovery_action
            == RecoveryAction.NONE
        )

    @computed_field
    @property
    def requires_recovery(self) -> bool:

        return self.recovery_action in {
            RecoveryAction.CONTROLLED_RETRY,
            RecoveryAction.REINDEX_REQUIRED,
            RecoveryAction.MANUAL_REVIEW,
        }

    @computed_field
    @property
    def safe_to_skip(self) -> bool:

        # A reconciliation result is only a snapshot.
        # The coordinator must authorize skipping.
        return False

    @model_validator(mode="after")
    def validate_result(self):

        if not self.collection_name.strip():

            raise ValueError(
                "Collection name cannot be blank."
            )

        if not self.reason.strip():

            raise ValueError(
                "Reason cannot be blank."
            )

        if self.registry_status not in {
            None,
            "pending",
            "indexing",
            "indexed",
            "failed",
        }:

            raise ValueError(
                "Unknown registry status."
            )

        if (
            self.status
            == ReconciliationStatus.CONSISTENT
            and not self.verification_passed
        ):

            raise ValueError(
                "Consistent storage requires complete "
                "successful verification."
            )

        if (
            self.status
            != ReconciliationStatus.CONSISTENT
            and self.recovery_action
            == RecoveryAction.NONE
        ):

            raise ValueError(
                "Non-consistent results require "
                "an explicit next action."
            )

        if (
            self.status
            == ReconciliationStatus.STORAGE_UNAVAILABLE
            and self.storage_available
        ):

            raise ValueError(
                "Storage availability is inconsistent."
            )

        if (
            self.status
            == ReconciliationStatus.REGISTRY_UNAVAILABLE
            and self.registry_available
        ):

            raise ValueError(
                "Registry availability is inconsistent."
            )

        return self
