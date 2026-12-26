
import hashlib

from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import pymupdf
import pytest

from backend.ingestion.chunker import TokenAwareChunker
from backend.ingestion.chunk_finalizer import ChunkFinalizer
from backend.ingestion.pipeline import DocumentIngestionPipeline

from backend.ingestion.exceptions import (
    DocumentNotFoundError,
    UnsupportedFileTypeError,
    EmptyDocumentError,
    CorruptedPDFError,
    EncryptedPDFError,
    NoExtractableTextError,
    IngestionIntegrityError,
)

from backend.ingestion.schemas import IngestionResult

from tests.test_ingestion.test_chunker import tokenizer


def create_pdf(
    path: Path,
    *page_texts: str,
) -> Path:
    """Generate a temporary PDF for integration tests."""

    with pymupdf.open() as document:

        for text in page_texts:

            page = document.new_page(
                width=612,
                height=792,
            )

            if text:

                page.insert_text(
                    (50, 50),
                    text,
                    fontsize=10,
                )

        document.set_metadata({
            "title": "ScholarRAG Integration Test",
            "author": "Test Author",
        })

        document.save(str(path))

    return path


@pytest.fixture
def pipeline(tokenizer):

    chunker = TokenAwareChunker(
        tokenizer=tokenizer,
        target_tokens=16,
        max_tokens=24,
    )

    finalizer = ChunkFinalizer(
        tokenizer=tokenizer,
        max_tokens=24,
        overlap_tokens=4,
    )

    return DocumentIngestionPipeline(
        chunker=chunker,
        finalizer=finalizer,
        small_chunk_threshold=4,
    )


@pytest.fixture
def sample_pdf(tmp_path):

    return create_pdf(
        tmp_path / "research.pdf",
        (
            "I. INTRODUCTION\n"
            "Machine learning improves research.\n"
            "Semantic search retrieves relevant content."
        ),
        (
            "II. METHODOLOGY\n"
            "The model uses machine learning.\n"
            "The research evaluates semantic search."
        ),
        (
            "III. CONCLUSION\n"
            "The model improves research."
        ),
    )


def test_successful_ingestion(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    assert isinstance(result, IngestionResult)
    assert result.total_chunks > 0
    assert result.metadata.total_pages == 3
    assert result.metrics is not None


def test_string_path_supported(pipeline, sample_pdf):

    result = pipeline.ingest(str(sample_pdf))

    assert result.total_chunks > 0


def test_document_fingerprint(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    expected = hashlib.sha256(
        sample_pdf.read_bytes()
    ).hexdigest()

    assert result.metadata.document_id == expected


def test_document_metadata(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    assert result.metadata.filename == "research.pdf"

    assert result.metadata.title == (
        "ScholarRAG Integration Test"
    )

    assert result.metadata.author == "Test Author"

    assert result.metadata.file_size_bytes == (
        sample_pdf.stat().st_size
    )


def test_page_coverage(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    assert {
        chunk.page_number
        for chunk in result.chunks
    } == {1, 2, 3}


def test_section_metadata(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    sections = {
        chunk.section_title
        for chunk in result.chunks
    }

    assert "INTRODUCTION" in sections
    assert "METHODOLOGY" in sections
    assert "CONCLUSION" in sections


def test_chunk_document_identity(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    assert all(
        chunk.document_id == result.metadata.document_id
        for chunk in result.chunks
    )


def test_unique_chunk_ids(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    ids = [
        chunk.chunk_id
        for chunk in result.chunks
    ]

    assert len(ids) == len(set(ids))


def test_uuid_version(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    assert all(
        UUID(chunk.chunk_id).version == 5
        for chunk in result.chunks
    )


def test_sequential_indices(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    assert [
        chunk.chunk_index
        for chunk in result.chunks
    ] == list(range(result.total_chunks))


def test_chunk_token_budget(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    assert all(
        chunk.token_count <= pipeline.chunker.max_tokens
        for chunk in result.chunks
    )


def test_embedding_compatibility(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    assert all(
        pipeline.tokenizer.fits_model(chunk.text)
        for chunk in result.chunks
    )


def test_deterministic_ingestion(pipeline, sample_pdf):

    first = pipeline.ingest(sample_pdf)
    second = pipeline.ingest(sample_pdf)

    assert first.metadata.document_id == (
        second.metadata.document_id
    )

    assert first.chunks == second.chunks


def test_metrics_consistency(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    metrics = result.metrics

    assert metrics.total_chunks == result.total_chunks

    assert metrics.total_pages == 3

    assert metrics.non_empty_pages == 3

    assert metrics.empty_pages == 0

    assert metrics.final_tokens == sum(
        chunk.token_count
        for chunk in result.chunks
    )

    assert metrics.original_tokens == sum(
        chunk.original_token_count
        for chunk in result.chunks
    )

    assert metrics.overlap_tokens == sum(
        chunk.overlap_token_count
        for chunk in result.chunks
    )


def test_processing_time(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    assert result.processing_time_seconds >= 0

    assert result.metrics.total_seconds == (
        result.processing_time_seconds
    )


def test_stage_timings(pipeline, sample_pdf):

    metrics = pipeline.ingest(sample_pdf).metrics

    timings = [
        metrics.validation_seconds,
        metrics.fingerprint_seconds,
        metrics.parsing_seconds,
        metrics.preprocessing_seconds,
        metrics.chunking_seconds,
        metrics.finalization_seconds,
        metrics.integrity_validation_seconds,
    ]

    assert all(value >= 0 for value in timings)

    assert sum(timings) <= (
        metrics.total_seconds + 0.00001
    )


def test_json_round_trip(pipeline, sample_pdf):

    result = pipeline.ingest(sample_pdf)

    serialized = result.model_dump_json()

    restored = IngestionResult.model_validate_json(
        serialized
    )

    assert restored.metadata == result.metadata
    assert restored.chunks == result.chunks
    assert restored.metrics == result.metrics


def test_empty_page_warning(pipeline, tmp_path):

    path = create_pdf(
        tmp_path / "empty_page.pdf",
        "Machine learning improves research.",
        "",
        "Semantic search retrieves information.",
    )

    result = pipeline.ingest(path)

    assert result.metrics.empty_pages == 1

    assert any(
        "Pages without extractable text: 2" in warning
        for warning in result.warnings
    )

    assert {
        chunk.page_number
        for chunk in result.chunks
    } == {1, 3}


def test_small_chunk_warning(pipeline, tmp_path):

    path = create_pdf(
        tmp_path / "short.pdf",
        "Machine.",
    )

    result = pipeline.ingest(path)

    assert any(
        "fewer than" in warning
        for warning in result.warnings
    )


def test_unclassified_warning(pipeline, tmp_path):

    path = create_pdf(
        tmp_path / "unclassified.pdf",
        "Machine learning improves research.",
    )

    result = pipeline.ingest(path)

    assert any(
        "no detected section" in warning
        for warning in result.warnings
    )


def test_missing_document(pipeline, tmp_path):

    with pytest.raises(DocumentNotFoundError):

        pipeline.ingest(
            tmp_path / "missing.pdf"
        )


def test_unsupported_document(pipeline, tmp_path):

    path = tmp_path / "document.txt"

    path.write_text(
        "Machine learning",
        encoding="utf-8",
    )

    with pytest.raises(UnsupportedFileTypeError):

        pipeline.ingest(path)


def test_empty_document(pipeline, tmp_path):

    path = tmp_path / "empty.pdf"

    path.touch()

    with pytest.raises(EmptyDocumentError):

        pipeline.ingest(path)


def test_corrupted_document(pipeline, tmp_path):

    path = tmp_path / "corrupted.pdf"

    path.write_bytes(
        b"%PDF-1.7\nInvalid PDF content"
    )

    with pytest.raises(CorruptedPDFError):

        pipeline.ingest(path)


def test_encrypted_document(pipeline, tmp_path):

    path = tmp_path / "encrypted.pdf"

    with pymupdf.open() as document:

        page = document.new_page()

        page.insert_text(
            (50, 50),
            "Protected research",
        )

        document.save(
            str(path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner-password",
            user_pw="user-password",
        )

    with pytest.raises(EncryptedPDFError):

        pipeline.ingest(path)


def test_no_extractable_text(pipeline, tmp_path):

    path = create_pdf(
        tmp_path / "blank.pdf",
        "",
        "",
    )

    with pytest.raises(NoExtractableTextError):

        pipeline.ingest(path)


def test_invalid_small_chunk_threshold(pipeline):

    with pytest.raises(ValueError):

        DocumentIngestionPipeline(
            chunker=pipeline.chunker,
            finalizer=pipeline.finalizer,
            small_chunk_threshold=0,
        )


def test_mismatched_token_budgets(pipeline):

    finalizer = ChunkFinalizer(
        tokenizer=pipeline.tokenizer,
        max_tokens=32,
        overlap_tokens=4,
    )

    with pytest.raises(ValueError):

        DocumentIngestionPipeline(
            chunker=pipeline.chunker,
            finalizer=finalizer,
        )


def test_no_finalized_chunks(
    pipeline,
    sample_pdf,
    monkeypatch,
):

    monkeypatch.setattr(
        pipeline.finalizer,
        "finalize",
        lambda drafts: [],
    )

    with pytest.raises(IngestionIntegrityError):

        pipeline.ingest(sample_pdf)


@pytest.mark.parametrize(
    "updates",
    [
        {"text": ""},
        {"original_text": ""},
        {"chunk_index": 999},
        {"document_id": "b" * 64},
        {"filename": "wrong.pdf"},
        {"page_number": 999},
        {"token_count": 999},
        {"original_token_count": 999},
        {"overlap_token_count": 999},
    ],
)
def test_corrupted_chunk_rejected(
    pipeline,
    sample_pdf,
    monkeypatch,
    updates,
):

    original_finalize = pipeline.finalizer.finalize

    def corrupt(drafts):

        chunks = original_finalize(drafts)

        chunks[0] = chunks[0].model_copy(
            update=updates
        )

        return chunks

    monkeypatch.setattr(
        pipeline.finalizer,
        "finalize",
        corrupt,
    )

    with pytest.raises(IngestionIntegrityError):

        pipeline.ingest(sample_pdf)


def test_duplicate_chunk_id_rejected(
    pipeline,
    sample_pdf,
    monkeypatch,
):

    original_finalize = pipeline.finalizer.finalize

    def corrupt(drafts):

        chunks = original_finalize(drafts)

        chunks[1] = chunks[1].model_copy(
            update={
                "chunk_id": chunks[0].chunk_id
            }
        )

        return chunks

    monkeypatch.setattr(
        pipeline.finalizer,
        "finalize",
        corrupt,
    )

    with pytest.raises(IngestionIntegrityError):

        pipeline.ingest(sample_pdf)


def test_missing_content_rejected(
    pipeline,
    sample_pdf,
    monkeypatch,
):

    original_finalize = pipeline.finalizer.finalize

    def remove_content(drafts):

        return original_finalize(drafts)[:-1]

    monkeypatch.setattr(
        pipeline.finalizer,
        "finalize",
        remove_content,
    )

    with pytest.raises(IngestionIntegrityError):

        pipeline.ingest(sample_pdf)


def test_validation_failure_stops_pipeline(
    pipeline,
    tmp_path,
    monkeypatch,
):

    fingerprint = Mock()

    monkeypatch.setattr(
        pipeline.fingerprinter,
        "generate",
        fingerprint,
    )

    with pytest.raises(DocumentNotFoundError):

        pipeline.ingest(
            tmp_path / "missing.pdf"
        )

    fingerprint.assert_not_called()


def test_component_exception_propagation(
    pipeline,
    sample_pdf,
    monkeypatch,
):

    error = RuntimeError(
        "Simulated parser failure"
    )

    monkeypatch.setattr(
        pipeline.parser,
        "parse",
        Mock(side_effect=error),
    )

    with pytest.raises(RuntimeError) as captured:

        pipeline.ingest(sample_pdf)

    assert captured.value is error
