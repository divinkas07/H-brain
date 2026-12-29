"""Application configuration loaded from environment variables."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, List

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_DEFAULT_SOURCE_DOMAINS = ["branham.org", "legacy.branham.org"]
_DEFAULT_PDF_DOMAINS = [
    "d2w09gj4mqt5u.cloudfront.net",
    "branham.org",
    "legacy.branham.org",
]


class Settings(BaseSettings):
    """Runtime settings for Branham Cloud Ingestion Worker."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    # Supabase
    SUPABASE_URL: str = Field(default="")
    SUPABASE_SERVICE_ROLE_KEY: str = Field(default="")

    # Embedding
    EMBEDDING_PROVIDER: str = Field(default="cloudflare")
    CLOUDFLARE_AI_GATEWAY_URL: str = Field(default="")
    CLOUDFLARE_AI_GATEWAY_SECRET: str = Field(default="")
    CLOUDFLARE_EMBEDDING_MODEL: str = Field(default="@cf/baai/bge-base-en-v1.5")
    CLOUDFLARE_EMBEDDING_DIMENSION: int = Field(default=768, ge=1, le=3072)
    CLOUDFLARE_REQUEST_TIMEOUT: int = Field(default=60, ge=5, le=300)
    CLOUDFLARE_GENERATION_MODEL: str = Field(default="@cf/meta/llama-3.3-70b-instruct-fp8-fast")
    CLOUDFLARE_RERANKER_MODEL: str = Field(default="@cf/baai/bge-reranker-base")
    GEMINI_API_KEY: str = Field(default="")
    GEMINI_EMBEDDING_MODEL: str = Field(default="gemini-embedding-001")
    GEMINI_EMBEDDING_DIMENSION: int = Field(default=768, ge=1, le=3072)
    LOCAL_EMBEDDING_MODEL: str = Field(default="BAAI/bge-base-en-v1.5")
    RUNPOD_EMBEDDING_URL: str = Field(default="")
    RUNPOD_API_KEY: str = Field(default="")
    EMBEDDING_BATCH_SIZE: int = Field(default=50, ge=1, le=100)
    GEMINI_REQUEST_TIMEOUT: int = Field(default=60, ge=5, le=300)
    GEMINI_MAX_INPUT_CHARS: int = Field(default=8000, ge=256, le=32000)
    EMBEDDING_MODEL: str = Field(default="gemini-embedding-001")
    EMBEDDING_DIMENSION: int = Field(default=768, ge=1, le=3072)

    # Worker & HTTP
    WORKER_CONCURRENCY: int = Field(default=2, ge=1, le=16)
    MAX_RETRIES: int = Field(default=3, ge=0, le=10)
    REQUEST_TIMEOUT: int = Field(default=60, ge=5, le=600)
    BATCH_SIZE: int = Field(default=50, ge=1, le=500)
    TEMP_DIR: Path = Field(default=Path("/tmp/branham"))

    # Authorization guard
    SOURCE_PERMISSION_CONFIRMED: bool = Field(default=False)

    # Discovery & Fetcher
    CATALOGUE_URL: str = Field(default="https://branham.org/en/MessageAudio/a")
    ALLOWED_SOURCE_DOMAINS: Annotated[List[str], NoDecode] = Field(
        default_factory=lambda: list(_DEFAULT_SOURCE_DOMAINS)
    )
    ALLOWED_PDF_DOMAINS: Annotated[List[str], NoDecode] = Field(
        default_factory=lambda: list(_DEFAULT_PDF_DOMAINS)
    )
    MAX_PDF_SIZE_BYTES: int = Field(default=52_428_800, ge=1024)  # 50 MiB
    RATE_LIMIT_DELAY_SECONDS: float = Field(default=1.0, ge=0.0, le=60.0)
    USER_AGENT: str = Field(
        default="BranhamCloudIngestionWorker/1.0 (+https://branham.org)"
    )
    LOG_LEVEL: str = Field(default="INFO")
    PORT: int = Field(default=10000, ge=1, le=65535)
    WORKER_API_KEY: str = Field(default="")

    @field_validator("ALLOWED_SOURCE_DOMAINS", "ALLOWED_PDF_DOMAINS", mode="before")
    @classmethod
    def _parse_csv_domains(cls, value: object, info: ValidationInfo) -> List[str]:
        default_domains = (
            list(_DEFAULT_SOURCE_DOMAINS)
            if info.field_name == "ALLOWED_SOURCE_DOMAINS"
            else list(_DEFAULT_PDF_DOMAINS)
        )
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return default_domains
            if stripped.startswith("["):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, list):
                        items = [str(d).strip().lower() for d in parsed if str(d).strip()]
                        return items or default_domains
                except json.JSONDecodeError:
                    pass
            items = [d.strip().lower() for d in stripped.split(",") if d.strip()]
            return items or default_domains
        if isinstance(value, (list, tuple, set)):
            return [str(d).strip().lower() for d in value if str(d).strip()]
        return default_domains

    @field_validator("TEMP_DIR", mode="before")
    @classmethod
    def _parse_temp_dir(cls, value: object) -> Path:
        return Path(str(value))

    def ensure_temp_dir(self) -> Path:
        """Create temporary directory if it does not exist."""
        self.TEMP_DIR.mkdir(parents=True, exist_ok=True)
        return self.TEMP_DIR

    def validate_supabase_configured(self) -> None:
        """Ensure Supabase credentials are present when DB access is required."""
        if not self.SUPABASE_URL or not self.SUPABASE_SERVICE_ROLE_KEY:
            raise ValueError(
                "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be configured."
            )

    @property
    def active_embedding_model(self) -> str:
        """Return the active embedding model name for the configured provider."""
        if self.EMBEDDING_PROVIDER.lower() == "gemini":
            return self.GEMINI_EMBEDDING_MODEL
        if self.EMBEDDING_PROVIDER.lower() == "cloudflare":
            return self.CLOUDFLARE_EMBEDDING_MODEL
        return self.EMBEDDING_MODEL

    @property
    def active_embedding_dimension(self) -> int:
        """Return the active embedding vector dimension for the configured provider."""
        if self.EMBEDDING_PROVIDER.lower() == "gemini":
            return self.GEMINI_EMBEDDING_DIMENSION
        if self.EMBEDDING_PROVIDER.lower() == "cloudflare":
            return self.CLOUDFLARE_EMBEDDING_DIMENSION
        return self.EMBEDDING_DIMENSION

    def validate_gemini_configured(self) -> None:
        """Ensure Gemini API key is present when Gemini embedding provider is active."""
        if self.EMBEDDING_PROVIDER.lower() == "gemini" and not self.GEMINI_API_KEY.strip():
            raise ValueError(
                "GEMINI_API_KEY must be configured when EMBEDDING_PROVIDER=gemini."
            )

    def validate_cloudflare_gateway_configured(self) -> None:
        if not self.CLOUDFLARE_AI_GATEWAY_URL.strip() or not self.CLOUDFLARE_AI_GATEWAY_SECRET.strip():
            raise ValueError(
                "CLOUDFLARE_AI_GATEWAY_URL and CLOUDFLARE_AI_GATEWAY_SECRET must be configured."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
