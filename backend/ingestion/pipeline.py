
import logging

from pathlib import Path
from time import perf_counter

from backend.ingestion.validator import PDFValidator
from backend.ingestion.fingerprint import DocumentFingerprinter
from backend.ingestion.pdf_parser import PDFParser
from backend.ingestion.preprocessor import DocumentPreprocessor
from backend.ingestion.chunker import TokenAwareChunker
from backend.ingestion.chunk_finalizer import ChunkFinalizer

from backend.ingestion.exceptions import (
    IngestionIntegrityError,
)

from backend.ingestion.schemas import (
    DocumentChunk,
    ParsedDocument,
    IngestionMetrics,
    IngestionResult,
)

logger = logging.getLogger(__name__)


class DocumentIngestionPipeline:
    """Orchestrate local PDF ingestion from validation
    through citation-ready chunk generation."""

    def __init__(
        self,
        validator: PDFValidator | None=None,
        fingerprinter: DocumentFingerprinter | None=None,
        parser: PDFParser | None=None,
        preprocessor: DocumentPreprocessor | None=None,
        chunker: TokenAwareChunker | None=None,
        finalizer: ChunkFinalizer | None=None,
        small_chunk_threshold: int=64,
    ) -> None:

        self.validator = (
            validator
            if validator is not None
            else PDFValidator()
        )

        self.fingerprinter = (
            fingerprinter
            if fingerprinter is not None
            else DocumentFingerprinter()
        )

        self.parser = (
            parser
            if parser is not None
            else PDFParser()
        )

        self.preprocessor = (
            preprocessor
            if preprocessor is not None
            else DocumentPreprocessor()
        )

        self.chunker = (
            chunker
            if chunker is not None
            else TokenAwareChunker()
        )

        self.finalizer = (
            finalizer
            if finalizer is not None
            else ChunkFinalizer(
                tokenizer=self.chunker.tokenizer,
                max_tokens=self.chunker.max_tokens,
            )
        )

        self.tokenizer = self.chunker.tokenizer

        self.small_chunk_threshold = (
            small_chunk_threshold
        )

        if self.small_chunk_threshold <= 0:
            raise ValueError(
                "Small chunk threshold must be positive"
            )

        if self.chunker.max_tokens != self.finalizer.max_tokens:
            raise ValueError(
                "Chunker and finalizer token budgets must match"
            )

        if self.tokenizer is not self.finalizer.tokenizer:
            raise ValueError(
                "Chunker and finalizer must share a tokenizer"
            )

    def _validate_integrity(
        self,
        document: ParsedDocument,
        chunks: list[DocumentChunk],
    ) -> None:

        if not chunks:
            raise IngestionIntegrityError(
                "Ingestion produced no chunks"
            )

        chunk_ids = set()

        expected_pages = {
            page.page_number
            for page in document.pages
            if not page.is_empty
        }

        reconstructed_by_page = {
            page_number: []
            for page_number in expected_pages
        }

        for index, chunk in enumerate(chunks):

            if not chunk.text.strip():
                raise IngestionIntegrityError(
                    f"Chunk {index} is empty"
                )

            if not chunk.original_text:
                raise IngestionIntegrityError(
                    f"Chunk {index} has no original content"
                )

            if chunk.chunk_id in chunk_ids:
                raise IngestionIntegrityError(
                    f"Duplicate chunk ID: {chunk.chunk_id}"
                )

            chunk_ids.add(chunk.chunk_id)

            if chunk.chunk_index != index:
                raise IngestionIntegrityError(
                    "Chunk indices are not sequential"
                )

            if (
                chunk.document_id
                != document.metadata.document_id
            ):
                raise IngestionIntegrityError(
                    f"Incorrect document ID in chunk {index}"
                )

            if chunk.filename != document.metadata.filename:
                raise IngestionIntegrityError(
                    f"Incorrect filename in chunk {index}"
                )

            if chunk.page_number not in expected_pages:
                raise IngestionIntegrityError(
                    f"Invalid source page in chunk {index}"
                )

            actual_tokens = self.tokenizer.count_tokens(
                chunk.text
            )

            if actual_tokens != chunk.token_count:
                raise IngestionIntegrityError(
                    f"Incorrect token count in chunk {index}"
                )

            if actual_tokens > self.chunker.max_tokens:
                raise IngestionIntegrityError(
                    f"Chunk {index} exceeds token budget"
                )

            if not self.tokenizer.fits_model(chunk.text):
                raise IngestionIntegrityError(
                    f"Chunk {index} exceeds embedding capacity"
                )

            original_tokens = self.tokenizer.count_tokens(
                chunk.original_text
            )

            overlap_tokens = self.tokenizer.count_tokens(
                chunk.overlap_text
            )

            if original_tokens != chunk.original_token_count:
                raise IngestionIntegrityError(
                    f"Incorrect original token count in chunk {index}"
                )

            if overlap_tokens != chunk.overlap_token_count:
                raise IngestionIntegrityError(
                    f"Incorrect overlap token count in chunk {index}"
                )

            if overlap_tokens > self.finalizer.overlap_tokens:
                raise IngestionIntegrityError(
                    f"Chunk {index} exceeds overlap budget"
                )

            expected_text = (
                f"{chunk.overlap_text}\n\n"
                f"{chunk.original_text}"
                if chunk.overlap_text
                else chunk.original_text
            )

            if chunk.text != expected_text:
                raise IngestionIntegrityError(
                    f"Invalid finalized text in chunk {index}"
                )

            reconstructed_by_page[
                chunk.page_number
            ].append(chunk.original_text)

        # Validate content separately for each page.
        # Whitespace is ignored because exceptionally
        # long words may be split at character boundaries.

        for page in document.pages:

            if page.is_empty:
                continue

            source = "".join(page.text.split())

            reconstructed = "".join(
                "".join(text.split())
                for text in reconstructed_by_page[
                    page.page_number
                ]
            )

            if source != reconstructed:
                raise IngestionIntegrityError(
                    "Content preservation failed on "
                    f"page {page.page_number}"
                )

    def _collect_warnings(
        self,
        document: ParsedDocument,
        chunks: list[DocumentChunk],
    ) -> list[str]:

        warnings = []

        empty_pages = [
            page.page_number
            for page in document.pages
            if page.is_empty
        ]

        if empty_pages:
            warnings.append(
                "Pages without extractable text: "
                +", ".join(map(str, empty_pages))
            )

        small_chunks = sum(
            chunk.token_count < self.small_chunk_threshold
            for chunk in chunks
        )

        if small_chunks:
            warnings.append(
                f"{small_chunks} chunks contain fewer than "
                f"{self.small_chunk_threshold} tokens."
            )

        unclassified_chunks = sum(
            not chunk.section_path
            for chunk in chunks
        )

        if unclassified_chunks:
            warnings.append(
                f"{unclassified_chunks} chunks have no "
                "detected section."
            )

        return warnings

    def ingest(
        self,
        file_path: str | Path,
    ) -> IngestionResult:

        started = perf_counter()

        logger.info(
            "Starting document ingestion: %s",
            Path(file_path).name,
        )

        try:

            path = self.validator.validate(file_path)

            validated = perf_counter()

            document_id = self.fingerprinter.generate(
                path
            )

            fingerprinted = perf_counter()

            parsed = self.parser.parse(
                path,
                document_id,
            )

            parsed_at = perf_counter()

            document = self.preprocessor.preprocess(
                parsed
            )

            preprocessed = perf_counter()

            drafts = self.chunker.chunk(document)

            chunked = perf_counter()

            chunks = self.finalizer.finalize(drafts)

            finalized = perf_counter()

            self._validate_integrity(
                document,
                chunks,
            )

            integrity_validated = perf_counter()

            warnings = self._collect_warnings(
                document,
                chunks,
            )

            total_seconds = (
                perf_counter() - started
            )

            metrics = IngestionMetrics(
                validation_seconds=round(
                    validated - started, 6
                ),
                fingerprint_seconds=round(
                    fingerprinted - validated, 6
                ),
                parsing_seconds=round(
                    parsed_at - fingerprinted, 6
                ),
                preprocessing_seconds=round(
                    preprocessed - parsed_at, 6
                ),
                chunking_seconds=round(
                    chunked - preprocessed, 6
                ),
                finalization_seconds=round(
                    finalized - chunked, 6
                ),
                integrity_validation_seconds=round(
                    integrity_validated - finalized, 6
                ),
                total_seconds=round(
                    total_seconds, 6
                ),
                total_pages=document.metadata.total_pages,
                non_empty_pages=document.non_empty_pages,
                total_chunks=len(chunks),
                original_tokens=sum(
                    chunk.original_token_count
                    for chunk in chunks
                ),
                overlap_tokens=sum(
                    chunk.overlap_token_count
                    for chunk in chunks
                ),
                final_tokens=sum(
                    chunk.token_count
                    for chunk in chunks
                ),
            )

            result = IngestionResult(
                metadata=document.metadata,
                chunks=chunks,
                processing_time_seconds=round(
                    total_seconds, 6
                ),
                warnings=warnings,
                metrics=metrics,
            )

            logger.info(
                "Ingestion completed | Document: %s | "
                "Pages: %d | Chunks: %d | Time: %.3fs",
                result.metadata.filename,
                result.metadata.total_pages,
                result.total_chunks,
                result.processing_time_seconds,
            )

            return result

        except Exception:

            logger.exception(
                "Document ingestion failed: %s",
                Path(file_path).name,
            )

            raise
