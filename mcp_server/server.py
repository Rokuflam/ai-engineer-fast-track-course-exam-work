"""MCP server for the confirmed-reservation ledger.

Exposes the ledger as MCP tools so that the approval flow -- or any other MCP client, including
Claude Desktop -- can record a confirmed reservation without being given filesystem access.
That indirection is the point: the caller sends a validated reservation, not a path and some
bytes, so path traversal and delimiter injection are not things a caller can even express.

Run it:

    python -m mcp_server.server                    # stdio (default)
    python -m mcp_server.server --transport http   # streamable HTTP, needs MCP_AUTH_TOKEN

Registered in an MCP client's config as, for example::

    {
      "mcpServers": {
        "parking-ledger": {
          "command": "python",
          "args": ["-m", "mcp_server.server"],
          "env": {"LEDGER_PATH": "/srv/parking/ledger.txt"}
        }
      }
    }
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

# Running as `python -m mcp_server.server` from a checkout, without an editable install.
if __package__ in (None, ""):  # pragma: no cover - script entry
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mcp.server.fastmcp import FastMCP  # noqa: E402
from pydantic import Field, ValidationError  # noqa: E402

from parking_bot.config import get_settings  # noqa: E402
from parking_bot.ledger.models import LedgerEntry  # noqa: E402
from parking_bot.ledger.store import LedgerError, LedgerStore, get_ledger_store  # noqa: E402

logger = logging.getLogger(__name__)

INSTRUCTIONS = """\
Records confirmed parking reservations in an append-only ledger file.

Call `record_confirmed_reservation` only for reservations a human administrator has actually
approved. Writes are idempotent on the reservation reference, so retrying after a timeout is
safe and will not create a second entry.
"""

mcp = FastMCP("parking-ledger", instructions=INSTRUCTIONS)

#: Overridden by the tests; otherwise the settings-backed singleton.
_store_override: LedgerStore | None = None


def _store() -> LedgerStore:
    return _store_override if _store_override is not None else get_ledger_store()


def set_store(store: LedgerStore | None) -> None:
    """Point the server at a specific store. Used by tests."""
    global _store_override
    _store_override = store


@mcp.tool()
def record_confirmed_reservation(
    reference: str = Field(description="Reservation reference, e.g. PK-4H7KQ2."),
    name: str = Field(description="Customer's full name."),
    car_number: str = Field(description="Vehicle registration, e.g. AB12 CDE."),
    starts_at: str = Field(description="Start of the reservation period, ISO 8601."),
    ends_at: str = Field(description="End of the reservation period, ISO 8601."),
    approved_at: str = Field(
        default="", description="When the administrator approved it, ISO 8601. Defaults to now."
    ),
) -> dict:
    """Append an approved reservation to the ledger.

    Writes one line as `Name | Car Number | Reservation Period | Approval Time`. Idempotent on
    the reference: calling twice records one entry and reports the second as a duplicate.
    """
    try:
        entry = LedgerEntry(
            reference=reference,
            name=name,
            car_number=car_number,
            starts_at=_parse(starts_at, "starts_at"),
            ends_at=_parse(ends_at, "ends_at"),
            approved_at=(
                _parse(approved_at, "approved_at") if approved_at else datetime.now(UTC)
            ),
        )
    except (ValidationError, ValueError) as exc:
        # Returned rather than raised: the caller is a model or an agent, and a readable
        # reason lets it correct the input instead of retrying the same bad call.
        return {"written": False, "error": _explain(exc)}

    if entry.ends_at <= entry.starts_at:
        return {"written": False, "error": "the period must end after it starts"}

    try:
        result = _store().append(entry)
    except LedgerError as exc:
        logger.error("ledger write failed for %s: %s", entry.reference, exc)
        return {"written": False, "error": str(exc)}

    return result.model_dump()


@mcp.tool()
def read_ledger(
    limit: int = Field(default=20, ge=1, le=500, description="How many recent entries."),
) -> dict:
    """Read the most recent ledger entries, oldest first within the window."""
    try:
        return {"entries": _store().read(limit=limit)}
    except LedgerError as exc:
        return {"entries": [], "error": str(exc)}


@mcp.tool()
def is_recorded(
    reference: str = Field(description="Reservation reference to check."),
) -> dict:
    """Check whether a reservation has already been written to the ledger."""
    return {"reference": reference.strip().upper(), "recorded": _store().contains(reference)}


@mcp.tool()
def ledger_stats() -> dict:
    """Report the ledger's size, entry count, and when it was last written to."""
    stats = _store().stats()
    return {
        "path": stats.path,
        "entries": stats.entries,
        "size_bytes": stats.size_bytes,
        "last_written_at": (
            stats.last_written_at.isoformat() if stats.last_written_at else None
        ),
        "rotated_files": stats.rotated_files,
    }


def _parse(value: str, field: str) -> datetime:
    try:
        return datetime.fromisoformat(value.strip())
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"{field} is not an ISO 8601 date and time: {value!r}") from exc


def _explain(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
    return str(exc)


def build_http_app():
    """The streamable-HTTP ASGI app, wrapped in auth and rate limiting.

    Order matters: the rate limiter sits outside the token check so that a flood of
    unauthenticated requests is dropped cheaply rather than being compared against the secret
    one by one.
    """
    from mcp_server.security import BearerTokenMiddleware, RateLimitMiddleware

    settings = get_settings()
    app = mcp.streamable_http_app()
    app = BearerTokenMiddleware(app, settings.mcp_auth_token)
    return RateLimitMiddleware(app, settings.mcp_rate_limit_per_minute)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parking ledger MCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default="stdio",
        help="stdio (default, no open port) or streamable HTTP",
    )
    parser.add_argument("--host", help="override MCP_HOST for the HTTP transport")
    parser.add_argument("--port", type=int, help="override MCP_PORT for the HTTP transport")
    args = parser.parse_args(argv)

    # stdout is the MCP channel on the stdio transport, so logs must go to stderr or they
    # corrupt the protocol stream.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)

    settings = get_settings()

    if args.transport == "stdio":
        logger.info("parking-ledger MCP server on stdio, ledger=%s", _store().path)
        mcp.run("stdio")
        return 0

    if not settings.mcp_auth_token:
        print(
            "MCP_AUTH_TOKEN is not set. The HTTP transport writes to disk, so it will not "
            "start without a token. Generate one with:\n"
            "    python -c \"import secrets; print(secrets.token_urlsafe(32))\"",
            file=sys.stderr,
        )
        return 2

    import uvicorn

    host = args.host or settings.mcp_host
    port = args.port or settings.mcp_port
    logger.info("parking-ledger MCP server on http://%s:%s/mcp", host, port)
    uvicorn.run(build_http_app(), host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
