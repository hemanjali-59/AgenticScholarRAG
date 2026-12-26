
from datetime import datetime, timezone

from pydantic import BaseModel, Field, computed_field


class DocumentMetadata(BaseModel):
    """Metadata associated with an ingested document."""

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    filename: str = Field(min_length=1)

    file_size_bytes: int = Field(gt=0)

    file_type: str = "application/pdf"

    total_pages: int = Field(gt=0)

    title: str | None = None

    author: str | None = None

    subject: str | None = None

    keywords: str | None = None

    ingested_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class PageContent(BaseModel):
    """Extracted content from an individual PDF page."""

    page_number: int = Field(ge=1)

    text: str

    width: float = Field(gt=0)

    height: float = Field(gt=0)

    @computed_field
    @property
    def character_count(self) -> int:
        return len(self.text)

    @computed_field
    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @computed_field
    @property
    def is_empty(self) -> bool:
        return not bool(self.text.strip())


class ParsedDocument(BaseModel):
    """Complete extracted representation of a PDF."""

    metadata: DocumentMetadata

    pages: list[PageContent] = Field(min_length=1)

    @computed_field
    @property
    def total_characters(self) -> int:
        return sum(
            page.character_count for page in self.pages
        )

    @computed_field
    @property
    def total_words(self) -> int:
        return sum(
            page.word_count for page in self.pages
        )

    @computed_field
    @property
    def non_empty_pages(self) -> int:
        return sum(
            not page.is_empty for page in self.pages
        )


class DocumentChunk(BaseModel):
    """Final embedding-ready chunk with citation metadata."""

    chunk_id: str = Field(min_length=1)

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    filename: str = Field(min_length=1)

    page_number: int = Field(ge=1)

    segment_index: int = Field(default=0, ge=0)

    chunk_index: int = Field(ge=0)

    text: str = Field(min_length=1)

    original_text: str | None = None

    token_count: int = Field(default=0, ge=0)

    original_token_count: int = Field(
        default=0,
        ge=0,
    )

    overlap_text: str = ""

    overlap_token_count: int = Field(
        default=0,
        ge=0,
    )

    previous_chunk_id: str | None = None

    section_title: str | None = None

    section_path: list[str] = Field(
        default_factory=list
    )

    embedding_model: str | None = None

    chunking_version: str = "1.0.0"

    @computed_field
    @property
    def section_label(self) -> str | None:

        if self.section_path:
            return " > ".join(self.section_path)

        return self.section_title

    @computed_field
    @property
    def character_count(self) -> int:

        return len(self.text)

    @computed_field
    @property
    def word_count(self) -> int:

        return len(self.text.split())

    @computed_field
    @property
    def has_overlap(self) -> bool:

        return bool(self.overlap_text)

    @computed_field
    @property
    def citation_label(self) -> str:

        return f"{self.filename}, p. {self.page_number}"


class DocumentSegment(BaseModel):
    """Page-specific text belonging to a document section."""

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    filename: str = Field(min_length=1)

    page_number: int = Field(ge=1)

    segment_index: int = Field(ge=0)

    text: str = Field(min_length=1)

    section_path: list[str] = Field(
        default_factory=list
    )

    @computed_field
    @property
    def section_title(self) -> str | None:

        if not self.section_path:
            return None

        return self.section_path[-1]

    @computed_field
    @property
    def section_label(self) -> str | None:

        if not self.section_path:
            return None

        return " > ".join(self.section_path)

    @computed_field
    @property
    def character_count(self) -> int:

        return len(self.text)

    @computed_field
    @property
    def word_count(self) -> int:

        return len(self.text.split())


class ChunkDraft(BaseModel):
    """Intermediate chunk before overlap and ID assignment."""

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    filename: str = Field(min_length=1)

    page_number: int = Field(ge=1)

    segment_index: int = Field(ge=0)

    chunk_index: int = Field(ge=0)

    text: str = Field(min_length=1)

    token_count: int = Field(ge=0)

    section_path: list[str] = Field(
        default_factory=list
    )

    @computed_field
    @property
    def section_title(self) -> str | None:

        if not self.section_path:
            return None

        return self.section_path[-1]

    @computed_field
    @property
    def section_label(self) -> str | None:

        if not self.section_path:
            return None

        return " > ".join(self.section_path)

    @computed_field
    @property
    def character_count(self) -> int:

        return len(self.text)

    @computed_field
    @property
    def word_count(self) -> int:

        return len(self.text.split())


class IngestionMetrics(BaseModel):
    """Execution timings and ingestion statistics."""

    validation_seconds: float = Field(default=0, ge=0)
    fingerprint_seconds: float = Field(default=0, ge=0)
    parsing_seconds: float = Field(default=0, ge=0)
    preprocessing_seconds: float = Field(default=0, ge=0)
    chunking_seconds: float = Field(default=0, ge=0)
    finalization_seconds: float = Field(default=0, ge=0)
    integrity_validation_seconds: float = Field(default=0, ge=0)

    total_seconds: float = Field(default=0, ge=0)

    total_pages: int = Field(ge=1)
    non_empty_pages: int = Field(ge=0)
    total_chunks: int = Field(ge=1)

    original_tokens: int = Field(ge=0)
    overlap_tokens: int = Field(ge=0)
    final_tokens: int = Field(ge=0)

    @computed_field
    @property
    def empty_pages(self) -> int:
        return self.total_pages - self.non_empty_pages

    @computed_field
    @property
    def average_chunk_tokens(self) -> float:
        return round(
            self.final_tokens / self.total_chunks,
            2,
        )

    @computed_field
    @property
    def overlap_percentage(self) -> float:

        if self.original_tokens == 0:
            return 0.0

        return round(
            self.overlap_tokens
            / self.original_tokens
            * 100,
            4,
        )


class IngestionResult(BaseModel):
    """Final output of a successful document ingestion."""

    metadata: DocumentMetadata

    chunks: list[DocumentChunk] = Field(
        min_length=1
    )

    processing_time_seconds: float = Field(
        ge=0
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    metrics: IngestionMetrics | None = None

    @computed_field
    @property
    def total_chunks(self) -> int:
        return len(self.chunks)
