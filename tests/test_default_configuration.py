
import pymupdf
import pytest

from backend.core.config import settings

from backend.ingestion.pipeline import (
    DocumentIngestionPipeline,
)

from backend.services.embedding_service import (
    EmbeddingService,
)


def test_chunking_settings_exist():
    required_fields = [
        "chunk_target_tokens",
        "chunk_max_tokens",
        "chunk_overlap_tokens",
    ]

    for field in required_fields:
        assert hasattr(settings, field), (
            f"Missing configuration field: {field}"
        )


def test_chunking_configuration_is_valid():
    assert settings.chunk_target_tokens > 0

    assert (
        settings.chunk_target_tokens
        <= settings.chunk_max_tokens
    )

    assert (
        0
        <= settings.chunk_overlap_tokens
        < settings.chunk_max_tokens
    )


def test_embedding_configuration_is_valid():
    assert settings.embedding_dimensions == 384
    assert settings.embedding_max_tokens == 512
    assert settings.embedding_device == "cpu"
    assert settings.embedding_batch_size > 0

    assert (
        settings.chunk_max_tokens + 2
        <= settings.embedding_max_tokens
    )


@pytest.fixture
def sample_pdf(tmp_path):
    path = tmp_path / "configuration_test.pdf"

    document = pymupdf.open()

    try:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "Introduction\n"
            "Machine learning identifies patterns "
            "in research data.\n"
            "Semantic search retrieves relevant "
            "academic documents.",
        )

        document.save(str(path))

    finally:
        document.close()

    return path


def test_default_ingestion_pipeline_initialization():
    pipeline = DocumentIngestionPipeline()

    assert (
        pipeline.chunker.target_tokens
        == settings.chunk_target_tokens
    )

    assert (
        pipeline.chunker.max_tokens
        == settings.chunk_max_tokens
    )

    assert (
        pipeline.finalizer.overlap_tokens
        == settings.chunk_overlap_tokens
    )


def test_default_ingestion_pipeline_execution(sample_pdf):
    pipeline = DocumentIngestionPipeline()

    result = pipeline.ingest(sample_pdf)

    assert result.metadata.total_pages == 1
    assert len(result.chunks) > 0

    for chunk in result.chunks:
        assert chunk.text.strip()

        assert (
            chunk.token_count
            <= settings.chunk_max_tokens
        )


def test_default_embedding_service_initialization():
    service = EmbeddingService()

    assert service.is_loaded is False

    assert (
        service.dimensions
        == settings.embedding_dimensions
    )

    assert (
        service.max_tokens
        == settings.embedding_max_tokens
    )


def test_ingestion_embedding_compatibility(sample_pdf):
    pipeline = DocumentIngestionPipeline()

    result = pipeline.ingest(sample_pdf)

    service = EmbeddingService()

    for chunk in result.chunks:
        assert service.tokenizer.fits_model(
            chunk.text
        )

    assert service.is_loaded is False
