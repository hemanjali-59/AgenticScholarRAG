
import logging

from backend.core.config import settings
from backend.ingestion.exceptions import ChunkingError
from backend.ingestion.schemas import (
    ChunkDraft,
    DocumentSegment,
    ParsedDocument,
)
from backend.ingestion.segmenter import DocumentSegmenter
from backend.ingestion.text_splitter import AcademicTextSplitter
from backend.services.tokenizer_service import (
    TokenizerService,
    get_tokenizer_service,
)

logger = logging.getLogger(__name__)


class TokenAwareChunker:
    """Structure-aware chunking with strict token limits."""

    def __init__(
        self,
        tokenizer: TokenizerService | None=None,
        segmenter: DocumentSegmenter | None=None,
        text_splitter: AcademicTextSplitter | None=None,
        target_tokens: int | None=None,
        max_tokens: int | None=None,
    ) -> None:

        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else get_tokenizer_service()
        )

        self.segmenter = (
            segmenter
            if segmenter is not None
            else DocumentSegmenter()
        )

        self.text_splitter = (
            text_splitter
            if text_splitter is not None
            else AcademicTextSplitter()
        )

        self.target_tokens = (
            target_tokens
            if target_tokens is not None
            else settings.chunk_target_tokens
        )

        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else settings.chunk_max_tokens
        )

        self._validate_configuration()

    def _validate_configuration(self) -> None:

        if self.target_tokens <= 0:
            raise ValueError(
                "Target token count must be positive"
            )

        if self.max_tokens <= 0:
            raise ValueError(
                "Maximum token count must be positive"
            )

        if self.target_tokens > self.max_tokens:
            raise ValueError(
                "Target tokens cannot exceed maximum tokens"
            )

        if (
            self.max_tokens
            > self.tokenizer.available_content_tokens
        ):
            raise ValueError(
                "Chunk size exceeds embedding model capacity"
            )

    def _count_tokens(self, text: str) -> int:

        return self.tokenizer.count_tokens(text)

    def _fits_budget(self, text: str) -> bool:

        return (
            self._count_tokens(text) <= self.max_tokens
            and self.tokenizer.fits_model(text)
        )

    def _split_long_word(
        self,
        word: str,
    ) -> list[str]:
        """Fallback for a single oversized word."""

        pieces: list[str] = []
        buffer = ""

        for character in word:

            candidate = buffer + character

            if self._fits_budget(candidate):

                buffer = candidate
                continue

            if buffer:
                pieces.append(buffer)

            if not self._fits_budget(character):
                raise ChunkingError(
                    "A character exceeds the token budget"
                )

            buffer = character

        if buffer:
            pieces.append(buffer)

        return pieces

    def _split_oversized_unit(
        self,
        text: str,
    ) -> list[str]:
        """Split oversized units without silent truncation."""

        if not text.strip():
            return []

        if self._fits_budget(text):
            return [text]

        pieces: list[str] = []
        buffer = ""

        for word in text.split():

            if not self._fits_budget(word):

                if buffer:
                    pieces.append(buffer)
                    buffer = ""

                pieces.extend(
                    self._split_long_word(word)
                )

                continue

            candidate = (
                f"{buffer} {word}"
                if buffer
                else word
            )

            if self._fits_budget(candidate):

                buffer = candidate

            else:

                if buffer:
                    pieces.append(buffer)

                buffer = word

        if buffer:
            pieces.append(buffer)

        return pieces

    def _pack_segment(
        self,
        segment: DocumentSegment,
    ) -> list[str]:
        """Pack sentence units within one academic segment."""

        units = self.text_splitter.split(
            segment.text,
            section_title=segment.section_title,
        )

        chunks: list[str] = []
        buffer = ""

        for unit in units:

            if not unit.strip():
                continue

            if not self._fits_budget(unit):

                if buffer:
                    chunks.append(buffer)
                    buffer = ""

                chunks.extend(
                    self._split_oversized_unit(unit)
                )

                continue

            candidate = (
                f"{buffer} {unit}"
                if buffer
                else unit
            )

            if buffer and (
                self._count_tokens(buffer)
                >= self.target_tokens
                or not self._fits_budget(candidate)
            ):

                chunks.append(buffer)
                buffer = unit

            else:

                buffer = candidate

        if buffer:
            chunks.append(buffer)

        return chunks

    def _create_draft(
        self,
        segment: DocumentSegment,
        text: str,
        chunk_index: int,
    ) -> ChunkDraft:

        if not text.strip():
            raise ChunkingError(
                "Cannot create an empty chunk"
            )

        if not self._fits_budget(text):
            raise ChunkingError(
                "Generated chunk exceeds token budget"
            )

        return ChunkDraft(
            document_id=segment.document_id,
            filename=segment.filename,
            page_number=segment.page_number,
            segment_index=segment.segment_index,
            chunk_index=chunk_index,
            text=text,
            token_count=self._count_tokens(text),
            section_path=list(segment.section_path),
        )

    def chunk(
        self,
        document: ParsedDocument,
    ) -> list[ChunkDraft]:
        """Convert a parsed document into chunk drafts."""

        segments = self.segmenter.segment(document)

        drafts: list[ChunkDraft] = []

        for segment in segments:

            texts = self._pack_segment(segment)

            for text in texts:

                drafts.append(
                    self._create_draft(
                        segment=segment,
                        text=text,
                        chunk_index=len(drafts),
                    )
                )

        logger.info(
            "Chunked document: %s | Segments: %d | Chunks: %d",
            document.metadata.filename,
            len(segments),
            len(drafts),
        )

        return drafts
