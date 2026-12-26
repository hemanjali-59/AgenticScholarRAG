
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)


class DuplicateDecision(str, Enum):

    NEW_DOCUMENT = "new_document"

    PENDING_DOCUMENT = "pending_document"

    INDEXING_IN_PROGRESS = "indexing_in_progress"

    RETRY_REQUIRED = "retry_required"

    VERIFICATION_REQUIRED = "verification_required"

    CONFIGURATION_MISMATCH = "configuration_mismatch"


class DuplicateCandidate(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    filename: str = Field(
        min_length=1
    )

    file_size_bytes: int = Field(
        gt=0
    )

    configuration_fingerprint: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    collection_name: str = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_strings(self):

        if not self.filename.strip():

            raise ValueError(
                "Filename cannot be blank."
            )

        if not self.collection_name.strip():

            raise ValueError(
                "Collection name cannot be blank."
            )

        return self


class DuplicateDetectionResult(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    incoming_filename: str = Field(
        min_length=1
    )

    canonical_filename: str = Field(
        min_length=1
    )

    decision: DuplicateDecision

    registered: bool

    configuration_matches: bool | None = None

    collection_matches: bool | None = None

    filename_matches: bool | None = None

    registry_status: str | None = None

    attempt_count: int = Field(
        default=0,
        ge=0,
    )

    expected_chunks: int = Field(
        default=0,
        ge=0,
    )

    reason: str = Field(
        min_length=1
    )

    @computed_field
    @property
    def is_duplicate(self) -> bool:

        return self.registered

    @computed_field
    @property
    def requires_ingestion(self) -> bool:

        return self.decision in {
            DuplicateDecision.NEW_DOCUMENT,
            DuplicateDecision.PENDING_DOCUMENT,
            DuplicateDecision.RETRY_REQUIRED,
        }

    @computed_field
    @property
    def requires_storage_verification(self) -> bool:

        return (
            self.decision
            == DuplicateDecision.VERIFICATION_REQUIRED
        )

    @computed_field
    @property
    def safe_to_skip(self) -> bool:

        # Registry classification alone cannot prove
        # that the corresponding Qdrant vectors exist.

        return False

    @computed_field
    @property
    def filename_changed(self) -> bool:

        return self.filename_matches is False

    @model_validator(mode="after")
    def validate_consistency(self):

        if not self.registered:

            if self.decision != DuplicateDecision.NEW_DOCUMENT:

                raise ValueError(
                    "Unregistered documents must be new."
                )

            if any(
                value is not None
                for value in (
                    self.configuration_matches,
                    self.collection_matches,
                    self.filename_matches,
                    self.registry_status,
                )
            ):

                raise ValueError(
                    "Unregistered documents cannot have "
                    "existing registry comparisons."
                )

            if self.attempt_count != 0:

                raise ValueError(
                    "New documents cannot have attempts."
                )

            if self.expected_chunks != 0:

                raise ValueError(
                    "New documents cannot have stored chunks."
                )

            if (
                self.incoming_filename
                != self.canonical_filename
            ):

                raise ValueError(
                    "New document filenames must match."
                )

            return self

        if self.decision == DuplicateDecision.NEW_DOCUMENT:

            raise ValueError(
                "Registered documents cannot be new."
            )

        if self.registry_status not in {
            "pending",
            "indexing",
            "indexed",
            "failed",
        }:

            raise ValueError(
                "Invalid registry status."
            )

        if any(
            value is None
            for value in (
                self.configuration_matches,
                self.collection_matches,
                self.filename_matches,
            )
        ):

            raise ValueError(
                "Registered documents require "
                "comparison results."
            )

        actual_filename_match = (
            self.incoming_filename
            == self.canonical_filename
        )

        if self.filename_matches != actual_filename_match:

            raise ValueError(
                "Inconsistent filename comparison."
            )

        incompatible = (
            not self.configuration_matches
            or not self.collection_matches
        )

        if incompatible:

            if (
                self.decision
                != DuplicateDecision.CONFIGURATION_MISMATCH
            ):

                raise ValueError(
                    "Incompatible documents require "
                    "a configuration mismatch decision."
                )

        else:

            expected_decision = {
                "pending": DuplicateDecision.PENDING_DOCUMENT,
                "indexing": DuplicateDecision.INDEXING_IN_PROGRESS,
                "indexed": DuplicateDecision.VERIFICATION_REQUIRED,
                "failed": DuplicateDecision.RETRY_REQUIRED,
            }[self.registry_status]

            if self.decision != expected_decision:

                raise ValueError(
                    "Decision does not match registry status."
                )

        return self
