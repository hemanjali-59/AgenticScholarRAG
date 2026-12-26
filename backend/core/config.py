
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
    qdrant_url: str = "http://localhost:6333"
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

    # Embedding tokenizer configuration
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"

    embedding_max_tokens: int = Field(
        default=512,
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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
