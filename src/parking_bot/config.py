"""Central configuration, loaded from the environment (see .env.example)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings. Every field is overridable via an env var."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Anthropic ---
    anthropic_api_key: str = ""
    llm_model: str = "claude-opus-4-8"
    llm_max_tokens: int = 4096
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    # "disabled" keeps the interactive assistant fast; "adaptive" trades latency for depth.
    llm_thinking: Literal["disabled", "adaptive"] = "disabled"

    # --- Embeddings ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Vector store ---
    vector_store: Literal["milvus", "memory"] = "milvus"
    milvus_uri: str = "http://localhost:19530"
    milvus_collection: str = "parking_kb"

    # --- Persistence ---
    sqlite_path: Path = PROJECT_ROOT / "data" / "parking.db"
    checkpoint_path: Path = PROJECT_ROOT / "data" / "checkpoints.db"

    # --- API ---
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    def ensure_dirs(self) -> None:
        """Create parent directories for any file-backed settings."""
        for path in (self.sqlite_path, self.checkpoint_path):
            path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    settings = Settings()
    settings.ensure_dirs()
    return settings
