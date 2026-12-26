
import json
import logging

from uuid import UUID, uuid5

from backend.core.config import settings
from backend.ingestion.exceptions import ChunkingError
from backend.ingestion.schemas import (
    ChunkDraft,
    DocumentChunk,
)
from backend.ingestion.text_splitter import (
    AcademicTextSplitter,
)
from backend.services.tokenizer_service import (
    TokenizerService,
    get_tokenizer_service,
)

logger = logging.getLogger(__name__)


class ChunkFinalizer:
    """Finalize chunks with adaptive overlap and stable IDs."""

    CHUNKING_VERSION = "1.0.0"

    CHUNK_NAMESPACE = UUID(
        "adcf3df8-68a4-4b4f-9bc1-51e84c64d2ae"
    )

    REFERENCE_SECTIONS = {
        "references",
        "bibliography",
    }

    def __init__(
        self,
        tokenizer: TokenizerService | None=None,
        text_splitter: AcademicTextSplitter | None=None,
        overlap_tokens: int | None=None,
        max_tokens: int | None=None,
    ) -> None:

        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else get_tokenizer_service()
        )

        self.text_splitter = (
            text_splitter
            if text_splitter is not None
            else AcademicTextSplitter()
        )

        self.overlap_tokens = (
            overlap_tokens
            if overlap_tokens is not None
            else settings.chunk_overlap_tokens
        )

        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else settings.chunk_max_tokens
        )

        self._validate_configuration()

    def _validate_configuration(self) -> None:

        if self.overlap_tokens < 0:

            raise ValueError(
                "Overlap cannot be negative"
            )

        if self.max_tokens <= 0:

            raise ValueError(
                "Maximum token count must be positive"
            )

        if self.overlap_tokens >= self.max_tokens:

            raise ValueError(
                "Overlap must be smaller than maximum chunk size"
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

    @staticmethod
    def _combine(
        overlap: str,
        original: str,
    ) -> str:

        if not overlap:
            return original

        return f"{overlap}\n\n{original}"

    def _can_overlap(
        self,
        previous: ChunkDraft,
        current: ChunkDraft,
    ) -> bool:

        if self.overlap_tokens == 0:
            return False

        if (
            previous.document_id
            != current.document_id
        ):
            return False

        if previous.page_number != current.page_number:
            return False

        if previous.segment_index != current.segment_index:
            return False

        if previous.section_path != current.section_path:
            return False

        if current.chunk_index != previous.chunk_index + 1:
            return False

        if any(
            title.strip().casefold()
            in self.REFERENCE_SECTIONS
            for title in current.section_path
        ):
            return False

        return True

    def _valid_overlap(
        self,
        overlap: str,
        current_text: str,
    ) -> bool:

        if not overlap.strip():
            return False

        if (
            self._count_tokens(overlap)
            > self.overlap_tokens
        ):
            return False

        combined = self._combine(
            overlap,
            current_text,
        )

        return self._fits_budget(combined)

    def _select_overlap(
        self,
        previous: ChunkDraft,
        current: ChunkDraft,
    ) -> str:

        if not self._can_overlap(
            previous,
            current,
        ):
            return ""

        sentences = self.text_splitter.split_sentences(
            previous.text
        )

        selected = ""

        # Prefer complete trailing sentences.
        for sentence in reversed(sentences):

            candidate = (
                f"{sentence} {selected}"
                if selected
                else sentence
            )

            if not self._valid_overlap(
                candidate,
                current.text,
            ):
                break

            selected = candidate

        if selected:
            return selected

        # Fall back to trailing complete words.
        words = previous.text.split()

        for word in reversed(words):

            candidate = (
                f"{word} {selected}"
                if selected
                else word
            )

            if not self._valid_overlap(
                candidate,
                current.text,
            ):
                break

            selected = candidate

        return selected

    def _generate_chunk_id(
        self,
        draft: ChunkDraft,
        final_text: str,
    ) -> str:

        identity = {
            "document_id": draft.document_id,
            "page_number": draft.page_number,
            "segment_index": draft.segment_index,
            "chunk_index": draft.chunk_index,
            "section_path": draft.section_path,
            "embedding_model": self.tokenizer.model_name,
            "chunking_version": self.CHUNKING_VERSION,
            "text": final_text,
        }

        canonical_identity = json.dumps(
            identity,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return str(
            uuid5(
                self.CHUNK_NAMESPACE,
                canonical_identity,
            )
        )

    def finalize(
        self,
        drafts: list[ChunkDraft],
    ) -> list[DocumentChunk]:

        chunks: list[DocumentChunk] = []

        previous_draft: ChunkDraft | None = None

        for draft in drafts:

            if not draft.text.strip():

                raise ChunkingError(
                    "Cannot finalize an empty chunk"
                )

            if not self._fits_budget(draft.text):

                raise ChunkingError(
                    "Original chunk exceeds token budget"
                )

            overlap = ""

            if previous_draft is not None:

                overlap = self._select_overlap(
                    previous_draft,
                    draft,
                )

            final_text = self._combine(
                overlap,
                draft.text,
            )

            if not self._fits_budget(final_text):

                raise ChunkingError(
                    "Final chunk exceeds token budget"
                )

            chunk_id = self._generate_chunk_id(
                draft,
                final_text,
            )

            previous_chunk_id = (
                chunks[-1].chunk_id
                if overlap and chunks
                else None
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=draft.document_id,
                    filename=draft.filename,
                    page_number=draft.page_number,
                    segment_index=draft.segment_index,
                    chunk_index=draft.chunk_index,
                    text=final_text,
                    original_text=draft.text,
                    token_count=self._count_tokens(
                        final_text
                    ),
                    original_token_count=self._count_tokens(
                        draft.text
                    ),
                    overlap_text=overlap,
                    overlap_token_count=self._count_tokens(
                        overlap
                    ),
                    previous_chunk_id=previous_chunk_id,
                    section_title=draft.section_title,
                    section_path=list(
                        draft.section_path
                    ),
                    embedding_model=self.tokenizer.model_name,
                    chunking_version=self.CHUNKING_VERSION,
                )
            )

            previous_draft = draft

        logger.info(
            "Finalized %d chunks | Overlapping chunks: %d",
            len(chunks),
            sum(chunk.has_overlap for chunk in chunks),
        )

        return chunks
