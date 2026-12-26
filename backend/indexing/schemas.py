
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class ChunkPayload(BaseModel):
    """Persistent metadata associated with a vector."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    # Document identity

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    chunk_id: str

    filename: str = Field(min_length=1)

    # Source location

    page_number: int = Field(ge=1)

    segment_index: int = Field(ge=0)

    chunk_index: int = Field(ge=0)

    section_title: str | None = None

    section_path: list[str] = Field(
        default_factory=list
    )

    citation_label: str = Field(min_length=1)

    # Retrieval content

    text: str = Field(min_length=1)

    original_text: str = Field(min_length=1)

    overlap_text: str = ""

    previous_chunk_id: str | None = None

    # Token metadata

    token_count: int = Field(gt=0)

    original_token_count: int = Field(gt=0)

    overlap_token_count: int = Field(ge=0)

    # Embedding provenance

    embedding_model: str = Field(min_length=1)

    embedding_model_revision: str = Field(
        min_length=1
    )

    embedding_dimensions: int = Field(gt=0)

    embedding_normalized: Literal[True] = True

    embedding_dtype: Literal["float32"] = "float32"

    # Schema provenance

    chunking_version: str = Field(min_length=1)

    payload_schema_version: str = Field(
        min_length=1
    )

    @field_validator(
        "chunk_id",
        "previous_chunk_id",
    )
    @classmethod
    def validate_uuid(
        cls,
        value: str | None,
    ) -> str | None:

        if value is None:
            return None

        try:
            parsed = UUID(value)

        except ValueError as exc:
            raise ValueError(
                "Chunk ID must be a valid UUID."
            ) from exc

        if parsed.version != 5:
            raise ValueError(
                "Chunk ID must be UUID version 5."
            )

        if str(parsed) != value:
            raise ValueError(
                "Chunk ID must use canonical UUID format."
            )

        return value

    @field_validator(
        "filename",
        "text",
        "original_text",
        "citation_label",
        "embedding_model",
        "embedding_model_revision",
        "chunking_version",
        "payload_schema_version",
    )
    @classmethod
    def validate_non_blank(
        cls,
        value: str,
    ) -> str:

        if not value.strip():
            raise ValueError(
                "Value cannot be blank."
            )

        return value

    @field_validator("section_path")
    @classmethod
    def validate_section_path(
        cls,
        value: list[str],
    ) -> list[str]:

        if any(
            not section.strip()
            for section in value
        ):
            raise ValueError(
                "Section path contains blank headings."
            )

        return value

    @model_validator(mode="after")
    def validate_payload_consistency(self):

        expected_citation = (
            f"{self.filename}, p. {self.page_number}"
        )

        if self.citation_label != expected_citation:
            raise ValueError(
                "Citation label does not match "
                "filename and page number."
            )

        if self.section_path:
            if self.section_title != self.section_path[-1]:
                raise ValueError(
                    "Section title does not match "
                    "the section hierarchy."
                )

        if self.overlap_text:

            if not self.overlap_text.strip():
                raise ValueError(
                    "Overlap text cannot be whitespace."
                )

            if self.overlap_token_count <= 0:
                raise ValueError(
                    "Overlap token count must be positive."
                )

            if self.previous_chunk_id is None:
                raise ValueError(
                    "Overlap requires a previous chunk ID."
                )

            if self.previous_chunk_id == self.chunk_id:
                raise ValueError(
                    "A chunk cannot overlap itself."
                )

            expected_text = (
                self.overlap_text
                +"\n\n"
                +self.original_text
            )

        else:

            if self.overlap_token_count != 0:
                raise ValueError(
                    "Unexpected overlap token count."
                )

            if self.previous_chunk_id is not None:
                raise ValueError(
                    "Unexpected previous chunk ID."
                )

            expected_text = self.original_text

        if self.text != expected_text:
            raise ValueError(
                "Chunk text does not match "
                "original text and overlap."
            )

        return self


class IndexingMetrics(BaseModel):
    """Timing and throughput information."""

    embedding_seconds: float = Field(ge=0)

    point_construction_seconds: float = Field(ge=0)

    database_write_seconds: float = Field(ge=0)

    verification_seconds: float = Field(ge=0)

    total_seconds: float = Field(ge=0)

    points_per_second: float = Field(ge=0)


class IndexingResult(BaseModel):
    """Result of a completed indexing operation."""

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    filename: str = Field(min_length=1)

    collection_name: str = Field(min_length=1)

    total_chunks: int = Field(gt=0)

    points_written: int = Field(gt=0)

    batches_completed: int = Field(gt=0)

    verified_points: int = Field(ge=0)

    verification_performed: bool

    document_point_count: int = Field(ge=0)

    point_ids: list[str]

    metrics: IndexingMetrics

    @model_validator(mode="after")
    def validate_result(self):

        if self.points_written != self.total_chunks:
            raise ValueError(
                "Written point count does not "
                "match total chunks."
            )

        if len(self.point_ids) != self.points_written:
            raise ValueError(
                "Point ID count mismatch."
            )

        if len(set(self.point_ids)) != len(self.point_ids):
            raise ValueError(
                "Duplicate point IDs in indexing result."
            )

        if self.verification_performed:
            if self.verified_points != self.points_written:
                raise ValueError(
                    "Not all written points were verified."
                )

        elif self.verified_points != 0:
            raise ValueError(
                "Unexpected verified point count."
            )

        if self.document_point_count != self.total_chunks:
            raise ValueError(
                "Stored document point count mismatch."
            )

        return self
