
from functools import lru_cache
from pathlib import Path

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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
