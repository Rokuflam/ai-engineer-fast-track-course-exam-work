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

    # --- Administrator escalation ---
    # "inbox" keeps everything in the database and the admin panel: no external service, which
    # is what the tests and a local demo use. "email" and "rest" reach outside.
    admin_channel: Literal["inbox", "email", "rest"] = "inbox"
    admin_name: str = "Duty manager"
    approval_ttl_hours: int = 24

    # email channel
    smtp_host: str = "localhost"
    smtp_port: int = 1025
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_use_tls: bool = False
    smtp_from: str = "assistant@cityparkcentral.example"
    admin_email: str = "duty.manager@cityparkcentral.example"
    imap_host: str = ""
    imap_port: int = 993
    imap_username: str = ""
    imap_password: str = ""
    imap_mailbox: str = "INBOX"

    # rest channel
    admin_webhook_url: str = ""
    admin_webhook_token: str = ""
    #: Shared secret required on the inbound decision callback. Empty disables the callback,
    #: which is the safe default: an unauthenticated approval endpoint is worse than none.
    admin_callback_token: str = ""

    # --- Reservation ledger (MCP) ---
    # "stdio"  spawns the MCP server as a child process and speaks MCP over its pipes.
    #          No open port, no token to leak: the default.
    # "http"   connects to an already-running MCP server over streamable HTTP + bearer token.
    # "direct" skips MCP and calls the store in-process. The documented fallback.
    # "off"    disables ledger writing entirely.
    ledger_backend: Literal["stdio", "http", "direct", "off"] = "stdio"
    ledger_path: Path = PROJECT_ROOT / "data" / "ledger" / "confirmed-reservations.txt"
    #: Every path the server touches must resolve inside this directory.
    ledger_root: Path = PROJECT_ROOT / "data" / "ledger"
    ledger_max_bytes: int = 5 * 1024 * 1024
    #: Seconds to wait on an MCP call before giving up and queueing a retry.
    ledger_timeout_seconds: float = 15.0

    # http transport only
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8765
    mcp_url: str = "http://127.0.0.1:8765/mcp"
    #: Bearer token for the HTTP transport. Empty means the server refuses to start in HTTP
    #: mode -- an unauthenticated write endpoint is not a thing we will serve by accident.
    mcp_auth_token: str = ""
    #: Requests per minute per client on the HTTP transport.
    mcp_rate_limit_per_minute: int = 120

    def ensure_dirs(self) -> None:
        """Create parent directories for any file-backed settings."""
        for path in (self.sqlite_path, self.checkpoint_path, self.ledger_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_root.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    settings = Settings()
    settings.ensure_dirs()
    return settings
