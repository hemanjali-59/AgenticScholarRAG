
from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):

    # Application settings
    app_name: str = "ScholarRAG"
    app_version: str = "0.1.0"
    app_env: str = "development"

    # Qdrant settings
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "scholar_documents"
    qdrant_timeout: int = Field(default=30, gt=0)

    # Ollama settings
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen3:1.7b"
    ollama_fallback_model: str = "qwen3:4b"

    ollama_num_ctx: int = Field(default=4096, gt=0)
    ollama_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0
    )
    ollama_timeout: int = Field(default=180, gt=0)

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    # Document ingestion settings
    max_file_size_mb: int = Field(default=50, gt=0)

    max_pdf_pages: int = Field(default=500, gt=0)

    allowed_file_extensions: list[str] = Field(
        default_factory=lambda: [".pdf"]
    )

    pdf_extraction_strategy: Literal[
        "original",
        "sorted",
        "blocks",
    ] = "original"

    # Text preprocessing settings
    normalize_unicode: bool = True
    repair_hyphenation: bool = True
    normalize_whitespace: bool = True
    remove_repeated_headers_footers: bool = False
    header_footer_lines: int = Field(default=2, gt=0)
    header_footer_threshold: float = Field(
        default=0.6,
        gt=0,
        le=1,
    )

    # Embedding model configuration
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"

    embedding_model_revision: str = (
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    )

    embedding_max_tokens: int = Field(
        default=512,
        gt=0,
    )

    embedding_dimensions: int = Field(
        default=384,
        gt=0,
    )

    embedding_device: str = "cpu"

    embedding_batch_size: int = Field(
        default=1,
        gt=0,
    )

    embedding_local_files_only: bool = False

    embedding_use_query_instruction: bool = True

    embedding_query_instruction: str = (
        "Represent this sentence for searching relevant passages: "
    )

    embedding_norm_tolerance: float = Field(
        default=1e-5,
        gt=0,
    )

    embedding_torch_threads: int = Field(
        default=4,
        gt=0,
    )

    tokenizer_local_files_only: bool = False

    # Chunking configuration
    chunk_target_tokens: int = Field(
        default=384,
        gt=0,
    )

    chunk_max_tokens: int = Field(
        default=448,
        gt=0,
    )

    chunk_overlap_tokens: int = Field(
        default=64,
        ge=0,
    )

    # Qdrant collection configuration

    qdrant_distance: str = "Cosine"

    qdrant_hnsw_m: int = Field(
        default=16,
        gt=0,
    )

    qdrant_hnsw_ef_construct: int = Field(
        default=100,
        gt=0,
    )

    qdrant_shard_number: int = Field(
        default=1,
        gt=0,
    )

    qdrant_replication_factor: int = Field(
        default=1,
        gt=0,
    )

    qdrant_on_disk_vectors: bool = False

    qdrant_on_disk_payload: bool = True

    qdrant_collection_schema_version: str = "1.0.0"

    # Vector indexing configuration

    indexing_batch_size: int = Field(
        default=32,
        gt=0,
    )

    indexing_payload_schema_version: str = "1.0.0"

    indexing_verify_writes: bool = True

    # Document registry configuration

    registry_db_path: str = "data/registry/documents.sqlite3"

    registry_busy_timeout_ms: int = Field(
        default=5000,
        gt=0,
    )

    registry_journal_mode: str = "WAL"

    registry_synchronous: str = "FULL"

    registry_schema_version: int = Field(
        default=1,
        gt=0,
    )
    # Processing algorithm versions

    pdf_parser_version: str = "1.0.0"

    preprocessing_version: str = "1.0.0"

    section_detection_version: str = "1.0.0"

    text_segmentation_version: str = "1.0.0"

    embedding_pipeline_version: str = "1.0.0"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
