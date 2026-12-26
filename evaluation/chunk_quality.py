
import math

from collections import Counter
from statistics import mean, median, pstdev
from uuid import UUID

from backend.core.config import settings
from backend.ingestion.schemas import (
    DocumentChunk,
    ParsedDocument,
)
from backend.services.tokenizer_service import (
    TokenizerService,
    get_tokenizer_service,
)


class ChunkQualityEvaluator:
    """Evaluate structural and quantitative chunk quality."""

    def __init__(
        self,
        tokenizer: TokenizerService | None=None,
        max_tokens: int | None=None,
        target_tokens: int | None=None,
        overlap_tokens: int | None=None,
        small_chunk_threshold: int=64,
    ) -> None:

        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else get_tokenizer_service()
        )

        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else settings.chunk_max_tokens
        )

        self.target_tokens = (
            target_tokens
            if target_tokens is not None
            else settings.chunk_target_tokens
        )

        self.overlap_tokens = (
            overlap_tokens
            if overlap_tokens is not None
            else settings.chunk_overlap_tokens
        )

        self.small_chunk_threshold = (
            small_chunk_threshold
        )

        if not (
            0 < self.target_tokens
            <= self.max_tokens
            <= self.tokenizer.available_content_tokens
        ):
            raise ValueError(
                "Invalid token configuration"
            )

        if not 0 <= self.overlap_tokens < self.max_tokens:
            raise ValueError(
                "Invalid overlap configuration"
            )

        if self.small_chunk_threshold <= 0:
            raise ValueError(
                "Small chunk threshold must be positive"
            )

    @staticmethod
    def _percentage(
        numerator: int | float,
        denominator: int | float,
    ) -> float:

        if denominator == 0:
            return 0.0

        return round(
            numerator / denominator * 100,
            4,
        )

    @staticmethod
    def _percentile(
        values: list[int],
        percentile: float,
    ) -> int:

        if not values:
            return 0

        ordered = sorted(values)

        index = max(
            0,
            math.ceil(
                percentile / 100 * len(ordered)
            ) - 1,
        )

        return ordered[index]

    @staticmethod
    def _valid_uuid(value: str) -> bool:

        try:
            return UUID(value).version == 5

        except (ValueError, TypeError, AttributeError):
            return False

    @staticmethod
    def _remove_whitespace(text: str) -> str:

        return "".join(text.split())

    def _token_distribution(
        self,
        counts: list[int],
    ) -> dict:

        return {
            "minimum": min(counts, default=0),
            "maximum": max(counts, default=0),
            "mean": round(mean(counts), 2) if counts else 0,
            "median": median(counts) if counts else 0,
            "standard_deviation": (
                round(pstdev(counts), 2)
                if counts
                else 0
            ),
            "p95": self._percentile(counts, 95),
        }

    def _validate_overlap(
        self,
        chunks: list[DocumentChunk],
    ) -> bool:

        for index, chunk in enumerate(chunks):

            if chunk.original_text is None:
                return False

            if not chunk.has_overlap:

                if chunk.previous_chunk_id is not None:
                    return False

                if chunk.text != chunk.original_text:
                    return False

                continue

            if index == 0:
                return False

            previous = chunks[index - 1]

            if chunk.previous_chunk_id != previous.chunk_id:
                return False

            if chunk.document_id != previous.document_id:
                return False

            if chunk.page_number != previous.page_number:
                return False

            if chunk.segment_index != previous.segment_index:
                return False

            if chunk.section_path != previous.section_path:
                return False

            if chunk.chunk_index != previous.chunk_index + 1:
                return False

            if any(
                title.strip().casefold()
                in {"references", "bibliography"}
                for title in chunk.section_path
            ):
                return False

            if not previous.original_text:
                return False

            previous_words = previous.original_text.split()
            overlap_words = chunk.overlap_text.split()

            if not overlap_words:
                return False

            if previous_words[-len(overlap_words):] != overlap_words:
                return False

            expected_text = (
                f"{chunk.overlap_text}\n\n"
                f"{chunk.original_text}"
            )

            if chunk.text != expected_text:
                return False

        return True

    def evaluate(
        self,
        document: ParsedDocument,
        chunks: list[DocumentChunk],
        repeated_chunks: list[DocumentChunk] | None=None,
    ) -> dict:

        counts = [
            self.tokenizer.count_tokens(chunk.text)
            for chunk in chunks
        ]

        original_counts = [
            self.tokenizer.count_tokens(
                chunk.original_text or ""
            )
            for chunk in chunks
        ]

        overlap_counts = [
            self.tokenizer.count_tokens(
                chunk.overlap_text
            )
            for chunk in chunks
        ]

        total_tokens = sum(counts)
        original_tokens = sum(original_counts)
        overlap_tokens = sum(overlap_counts)

        original_words = [
            word
            for page in document.pages
            for word in page.text.split()
        ]

        reconstructed_words = [
            word
            for chunk in chunks
            for word in (
                chunk.original_text or ""
            ).split()
        ]

        source_characters = self._remove_whitespace(
            " ".join(
                page.text for page in document.pages
            )
        )

        reconstructed_characters = self._remove_whitespace(
            " ".join(
                chunk.original_text or ""
                for chunk in chunks
            )
        )

        expected_pages = {
            page.page_number
            for page in document.pages
            if not page.is_empty
        }

        represented_pages = {
            chunk.page_number
            for chunk in chunks
        }

        chunk_ids = [
            chunk.chunk_id
            for chunk in chunks
        ]

        small_chunks = sum(
            count < self.small_chunk_threshold
            for count in counts
        )

        oversized_chunks = sum(
            count > self.max_tokens
            for count in counts
        )

        overlapping_chunks = sum(
            chunk.has_overlap
            for chunk in chunks
        )

        page_distribution = Counter(
            chunk.page_number
            for chunk in chunks
        )

        section_distribution = Counter(
            chunk.section_label or "Unclassified"
            for chunk in chunks
        )

        checks = {
            "non_empty_chunks": (
                bool(chunks)
                and all(
                    chunk.text.strip()
                    for chunk in chunks
                )
            ),
            "character_content_preserved": (
                source_characters
                == reconstructed_characters
            ),
            "all_pages_preserved": (
                expected_pages
                == represented_pages
            ),
            "unique_chunk_ids": (
                len(set(chunk_ids))
                == len(chunk_ids)
            ),
            "valid_uuid5_ids": all(
                self._valid_uuid(value)
                for value in chunk_ids
            ),
            "sequential_chunk_indices": (
                [
                    chunk.chunk_index
                    for chunk in chunks
                ]
                == list(range(len(chunks)))
            ),
            "correct_document_metadata": all(
                chunk.document_id
                == document.metadata.document_id
                and chunk.filename
                == document.metadata.filename
                for chunk in chunks
            ),
            "token_counts_accurate": all(
                chunk.token_count == actual
                and chunk.original_token_count == original
                and chunk.overlap_token_count == overlap
                for chunk, actual, original, overlap
                in zip(
                    chunks,
                    counts,
                    original_counts,
                    overlap_counts,
                )
            ),
            "within_chunk_budget": (
                oversized_chunks == 0
            ),
            "within_embedding_capacity": all(
                self.tokenizer.fits_model(chunk.text)
                for chunk in chunks
            ),
            "within_overlap_budget": all(
                count <= self.overlap_tokens
                for count in overlap_counts
            ),
            "valid_overlap_boundaries": (
                self._validate_overlap(chunks)
            ),
        }

        reproducibility = {
            "evaluated": repeated_chunks is not None,
            "deterministic_ids": None,
            "identical_outputs": None,
        }

        if repeated_chunks is not None:

            deterministic_ids = (
                chunk_ids
                == [
                    chunk.chunk_id
                    for chunk in repeated_chunks
                ]
            )

            identical_outputs = (
                chunks == repeated_chunks
            )

            reproducibility.update({
                "deterministic_ids": deterministic_ids,
                "identical_outputs": identical_outputs,
            })

            checks["deterministic_ids"] = (
                deterministic_ids
            )

            checks["identical_outputs"] = (
                identical_outputs
            )

        warnings = []

        if small_chunks:

            warnings.append(
                f"{small_chunks} chunks contain fewer than "
                f"{self.small_chunk_threshold} tokens."
            )

        if original_words != reconstructed_words:

            warnings.append(
                "Word boundaries differ from the source. "
                "Inspect character-level splitting."
            )

        if repeated_chunks is None:

            warnings.append(
                "Reproducibility was not evaluated."
            )

        return {
            "document": {
                "document_id": document.metadata.document_id,
                "filename": document.metadata.filename,
                "total_pages": document.metadata.total_pages,
            },
            "configuration": {
                "embedding_model": self.tokenizer.model_name,
                "target_tokens": self.target_tokens,
                "max_tokens": self.max_tokens,
                "overlap_tokens": self.overlap_tokens,
                "small_chunk_threshold": (
                    self.small_chunk_threshold
                ),
            },
            "summary": {
                "total_chunks": len(chunks),
                "original_tokens": original_tokens,
                "overlap_tokens": overlap_tokens,
                "final_tokens": total_tokens,
                "original_words": len(original_words),
                "reconstructed_words": len(reconstructed_words),
                "word_sequence_preserved": (
                    original_words == reconstructed_words
                ),
            },
            "token_distribution": (
                self._token_distribution(counts)
            ),
            "efficiency": {
                "small_chunks": small_chunks,
                "small_chunk_percentage": self._percentage(
                    small_chunks,
                    len(chunks),
                ),
                "oversized_chunks": oversized_chunks,
                "budget_utilization_percentage": (
                    self._percentage(
                        total_tokens,
                        len(chunks) * self.max_tokens,
                    )
                ),
            },
            "redundancy": {
                "overlapping_chunks": overlapping_chunks,
                "overlapping_chunk_percentage": (
                    self._percentage(
                        overlapping_chunks,
                        len(chunks),
                    )
                ),
                "overlap_token_percentage": (
                    self._percentage(
                        overlap_tokens,
                        original_tokens,
                    )
                ),
                "net_token_growth_percentage": (
                    self._percentage(
                        total_tokens - original_tokens,
                        original_tokens,
                    )
                ),
            },
            "coverage": {
                "expected_pages": sorted(expected_pages),
                "represented_pages": sorted(represented_pages),
                "page_coverage_percentage": (
                    self._percentage(
                        len(
                            expected_pages
                            & represented_pages
                        ),
                        len(expected_pages),
                    )
                ),
                "chunks_per_page": dict(
                    sorted(page_distribution.items())
                ),
                "chunks_per_section": dict(
                    section_distribution
                ),
            },
            "reproducibility": reproducibility,
            "integrity_checks": checks,
            "warnings": warnings,
            "passed": all(checks.values()),
        }
