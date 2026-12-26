"""Application configuration powered by pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = Field(default="permission-aware-ops-agent")
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    auto_seed: bool = Field(default=True)

    # Zero-cost deterministic mode when True (default) or when LLM_API_KEY is empty.
    demo_mode: bool = Field(default=True)

    # PostgreSQL 16 + pgvector (supports sqlite+aiosqlite for local standalone tests/evals).
    database_url: str = Field(
        default="postgresql+asyncpg://ops_user:ops_password@localhost:5432/ops_agent"
    )

    # Redis for rate limiting + HITL notifications.
    redis_url: str = Field(default="redis://localhost:6379/0")

    # JWT Security
    jwt_secret: str = Field(default="dev-only-change-me-in-production-64-bytes-minimum-secret")
    jwt_algorithm: str = Field(default="HS256")
    jwt_expire_minutes: int = Field(default=120, ge=5, le=1440)

    # Live LLM Endpoint Configuration (OpenAI, Anthropic, Gemini, OpenAI-compatible).
    llm_provider: str = Field(default="openai")
    llm_api_key: str = Field(default="")
    llm_base_url: str = Field(default="https://api.openai.com/v1")
    llm_model: str = Field(default="gpt-4o-mini")
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=120.0)

    # Vector dimensions for pgvector column and local deterministic embeddings.
    embedding_dim: int = Field(default=128, ge=32, le=1536)

    # Rate limits
    rate_limit_default: str = Field(default="60/minute")
    rate_limit_agent: str = Field(default="30/minute")

    # CORS origins (comma-separated string)
    cors_origins: str = Field(default="http://localhost:8000,http://127.0.0.1:8000")

    @field_validator("llm_provider")
    @classmethod
    def normalize_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        allowed = {"openai", "anthropic", "gemini", "openai_compatible"}
        if normalized not in allowed:
            raise ValueError(f"llm_provider must be one of {sorted(allowed)}")
        return normalized

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def live_llm_enabled(self) -> bool:
        return (not self.demo_mode) and bool(self.llm_api_key.strip())

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings singleton."""
    return Settings()
