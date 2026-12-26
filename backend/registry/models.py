
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from backend.registry.configuration import (
    is_valid_sha256,
    canonical_json_bytes,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def validate_sha256(value: str) -> str:

    if not is_valid_sha256(value):

        raise ValueError(
            "Expected a lowercase SHA256 digest."
        )

    return value


def validate_uuid5(value: str) -> str:

    try:

        parsed = UUID(value)

    except (ValueError, TypeError) as exc:

        raise ValueError(
            "Invalid chunk UUID."
        ) from exc

    if parsed.version != 5:

        raise ValueError(
            "Chunk ID must be a UUID version 5."
        )

    if str(parsed) != value:

        raise ValueError(
            "Chunk UUID must use canonical format."
        )

    return value


def validate_nonempty(value: str) -> str:

    if not value.strip():

        raise ValueError(
            "Value must not be empty."
        )

    return value


def validate_timestamp(
    value: datetime | None,
) -> datetime | None:

    if value is None:

        return None

    if (
        value.tzinfo is None
        or value.utcoffset() is None
    ):

        raise ValueError(
            "Timestamp must be timezone-aware."
        )

    return value.astimezone(timezone.utc)


class RegistryModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


class DocumentStatus(str, Enum):

    PENDING = "pending"

    INDEXING = "indexing"

    INDEXED = "indexed"

    FAILED = "failed"


class DocumentRegistration(RegistryModel):

    document_id: str

    filename: str = Field(min_length=1)

    file_size_bytes: int = Field(
        gt=0,
        strict=True,
    )

    configuration_fingerprint: str

    collection_name: str = Field(
        min_length=1
    )

    @field_validator(
        "document_id",
        "configuration_fingerprint",
    )
    @classmethod
    def validate_hashes(cls, value):

        return validate_sha256(value)

    @field_validator(
        "filename",
        "collection_name",
    )
    @classmethod
    def validate_strings(cls, value):

        return validate_nonempty(value)


class RegisteredDocument(DocumentRegistration):

    total_pages: int | None = Field(
        default=None,
        gt=0,
        strict=True,
    )

    status: DocumentStatus = (
        DocumentStatus.PENDING
    )

    expected_chunks: int = Field(
        default=0,
        ge=0,
        strict=True,
    )

    attempt_count: int = Field(
        default=0,
        ge=0,
        strict=True,
    )

    last_error: str | None = None

    created_at: datetime = Field(
        default_factory=utc_now
    )

    updated_at: datetime = Field(
        default_factory=utc_now
    )

    indexed_at: datetime | None = None

    @field_validator(
        "created_at",
        "updated_at",
        "indexed_at",
    )
    @classmethod
    def validate_timestamps(cls, value):

        return validate_timestamp(value)

    @model_validator(mode="after")
    def validate_lifecycle(self):

        if self.updated_at < self.created_at:

            raise ValueError(
                "Updated timestamp precedes creation."
            )

        if self.indexed_at is not None:

            if not (
                self.created_at
                <= self.indexed_at
                <= self.updated_at
            ):

                raise ValueError(
                    "Invalid indexed timestamp."
                )

        if self.status == DocumentStatus.PENDING:

            if (
                self.attempt_count != 0
                or self.expected_chunks != 0
                or self.indexed_at is not None
                or self.last_error is not None
            ):

                raise ValueError(
                    "Invalid pending document state."
                )

        if self.status == DocumentStatus.INDEXING:

            if (
                self.attempt_count < 1
                or self.indexed_at is not None
                or self.last_error is not None
            ):

                raise ValueError(
                    "Invalid indexing document state."
                )

        if self.status == DocumentStatus.INDEXED:

            if (
                self.total_pages is None
                or self.expected_chunks < 1
                or self.attempt_count < 1
                or self.indexed_at is None
                or self.last_error is not None
            ):

                raise ValueError(
                    "Incomplete indexed document."
                )

        if self.status == DocumentStatus.FAILED:

            if (
                self.attempt_count < 1
                or not self.last_error
                or not self.last_error.strip()
            ):

                raise ValueError(
                    "Failed document requires "
                    "an indexing attempt and error."
                )

        if (
            self.expected_chunks > 0
            and self.total_pages is None
        ):

            raise ValueError(
                "Chunk manifest requires page count."
            )

        return self

    @property
    def is_indexed(self) -> bool:

        return self.status == DocumentStatus.INDEXED

    @property
    def is_retryable(self) -> bool:

        return self.status == DocumentStatus.FAILED


class ChunkManifestEntry(RegistryModel):

    document_id: str

    chunk_id: str

    chunk_index: int = Field(
        ge=0,
        strict=True,
    )

    page_number: int = Field(
        gt=0,
        strict=True,
    )

    payload_sha256: str

    @field_validator(
        "document_id",
        "payload_sha256",
    )
    @classmethod
    def validate_hashes(cls, value):

        return validate_sha256(value)

    @field_validator("chunk_id")
    @classmethod
    def validate_chunk_id(cls, value):

        return validate_uuid5(value)


class DocumentManifest(RegistryModel):

    document_id: str

    total_pages: int = Field(
        gt=0,
        strict=True,
    )

    entries: tuple[
        ChunkManifestEntry, ...
    ] = Field(min_length=1)

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, value):

        return validate_sha256(value)

    @model_validator(mode="after")
    def validate_entries(self):

        seen_ids = set()

        for index, entry in enumerate(
            self.entries
        ):

            if (
                entry.document_id
                != self.document_id
            ):

                raise ValueError(
                    "Manifest contains a chunk "
                    "from another document."
                )

            if entry.chunk_id in seen_ids:

                raise ValueError(
                    "Duplicate chunk ID."
                )

            seen_ids.add(entry.chunk_id)

            if entry.chunk_index != index:

                raise ValueError(
                    "Chunk indexes must be "
                    "ordered and contiguous."
                )

            if (
                entry.page_number
                > self.total_pages
            ):

                raise ValueError(
                    "Chunk page exceeds document "
                    "page count."
                )

        return self

    @property
    def total_chunks(self) -> int:

        return len(self.entries)

    @property
    def chunk_ids(self) -> tuple[str, ...]:

        return tuple(
            entry.chunk_id
            for entry in self.entries
        )


class DocumentEvent(RegistryModel):

    event_id: int | None = Field(
        default=None,
        gt=0,
        strict=True,
    )

    document_id: str

    event_type: str = Field(
        min_length=1
    )

    previous_status: DocumentStatus | None = None

    new_status: DocumentStatus | None = None

    details: dict[str, Any] = Field(
        default_factory=dict
    )

    created_at: datetime = Field(
        default_factory=utc_now
    )

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, value):

        return validate_sha256(value)

    @field_validator("event_type")
    @classmethod
    def validate_event_type(cls, value):

        return validate_nonempty(value)

    @field_validator("created_at")
    @classmethod
    def validate_created_at(cls, value):

        return validate_timestamp(value)

    @field_validator("details")
    @classmethod
    def validate_details(cls, value):

        canonical_json_bytes(value)

        return value


class RegistrationResult(RegistryModel):

    document: RegisteredDocument

    created: bool

    configuration_matches: bool

    filename_matches: bool

    @model_validator(mode="after")
    def validate_result(self):

        if self.created:

            if (
                not self.configuration_matches
                or not self.filename_matches
                or self.document.status
                != DocumentStatus.PENDING
            ):

                raise ValueError(
                    "Invalid new registration result."
                )

        return self
