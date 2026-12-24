"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    EMBEDDING_MODEL: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    EMBEDDING_DIMENSION: int = Field(default=384, ge=1)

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
    ALLOWED_SOURCE_DOMAINS: List[str] = Field(
        default_factory=lambda: ["branham.org", "legacy.branham.org"]
    )
    ALLOWED_PDF_DOMAINS: List[str] = Field(
        default_factory=lambda: [
            "d2w09gj4mqt5u.cloudfront.net",
            "branham.org",
            "legacy.branham.org",
        ]
    )
    MAX_PDF_SIZE_BYTES: int = Field(default=52_428_800, ge=1024)  # 50 MiB
    RATE_LIMIT_DELAY_SECONDS: float = Field(default=1.0, ge=0.0, le=60.0)
    USER_AGENT: str = Field(
        default="BranhamCloudIngestionWorker/1.0 (+https://branham.org)"
    )
    LOG_LEVEL: str = Field(default="INFO")

    @field_validator("ALLOWED_SOURCE_DOMAINS", "ALLOWED_PDF_DOMAINS", mode="before")
    @classmethod
    def _parse_csv_domains(cls, value: object) -> List[str]:
        if isinstance(value, str):
            return [d.strip().lower() for d in value.split(",") if d.strip()]
        if isinstance(value, list):
            return [str(d).strip().lower() for d in value if str(d).strip()]
        return []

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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
