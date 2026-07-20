"""Clients for writing to the reservation ledger.

Four backends behind one synchronous interface:

``stdio``   spawn the MCP server as a child process and speak MCP down its pipes. The default:
            no open port, nothing to authenticate against, nothing to leak.
``http``    connect to an already-running MCP server over streamable HTTP with a bearer token.
``direct``  skip MCP and call the store in-process. The documented fallback for when running a
            separate server is not practical.
``off``     do nothing, for tests and for deployments that do not want the file.

The awkward part is that the MCP SDK is async and everything that calls this -- the approval
service, a FastAPI sync route, Streamlit -- is not. Rather than sprinkling ``asyncio.run`` at
the call sites, which would spawn and tear down a subprocess on every write, the MCP client
owns one background thread with one event loop and one long-lived session.

That session is driven by a single task pulling jobs off a queue. This is deliberate: anyio
cancel scopes are bound to the task that created them, so entering the stdio context in one
task and exiting it in another produces the sort of cancellation error that only appears under
load. One task owns the connection for its whole life.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import queue
import sys
import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from parking_bot.ledger.models import LedgerEntry, LedgerResult

logger = logging.getLogger(__name__)

_SHUTDOWN = object()


class LedgerUnavailableError(RuntimeError):
    """Raised when the ledger could not be written to. The caller should queue a retry."""


@runtime_checkable
class LedgerClient(Protocol):
    """What the approval flow needs from a ledger, whatever is behind it."""

    name: str

    def record(self, entry: LedgerEntry) -> LedgerResult: ...

    def health(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


# --- trivial backends ---------------------------------------------------------------


class DisabledLedgerClient:
    """Records nothing and says so."""

    name = "off"

    def record(self, entry: LedgerEntry) -> LedgerResult:
        return LedgerResult(
            written=False,
            reference=entry.reference,
            line=entry.render(),
            detail="ledger writing is disabled (LEDGER_BACKEND=off)",
        )

    def health(self) -> dict[str, Any]:
        return {"backend": self.name, "ok": True, "detail": "disabled"}

    def close(self) -> None:
        return None


class DirectLedgerClient:
    """Calls the store in-process, with no MCP in the way.

    The fallback the brief allows for. Same store, same validation, same locking -- the only
    thing missing is the process boundary, so a bug in a caller can reach the file directly.
    """

    name = "direct"

    def __init__(self, store=None) -> None:
        self._store = store

    @property
    def store(self):
        if self._store is None:
            from parking_bot.ledger.store import get_ledger_store

            self._store = get_ledger_store()
        return self._store

    def record(self, entry: LedgerEntry) -> LedgerResult:
        from parking_bot.ledger.store import LedgerError

        try:
            return self.store.append(entry)
        except LedgerError as exc:
            raise LedgerUnavailableError(str(exc)) from exc

    def health(self) -> dict[str, Any]:
        stats = self.store.stats()
        return {
            "backend": self.name,
            "ok": True,
            "path": stats.path,
            "entries": stats.entries,
        }

    def close(self) -> None:
        return None


# --- MCP backend ---------------------------------------------------------------------


class McpLedgerClient:
    """Speaks MCP to the ledger server over stdio or streamable HTTP."""

    def __init__(
        self,
        *,
        transport: str = "stdio",
        url: str = "",
        auth_token: str = "",
        command: list[str] | None = None,
        env: dict[str, str] | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.name = f"mcp-{transport}"
        self._transport = transport
        self._url = url
        self._auth_token = auth_token
        self._command = command or [sys.executable, "-m", "mcp_server.server"]
        self._env = env
        self._timeout = timeout

        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._start_error: BaseException | None = None
        self._guard = threading.Lock()

    # --- lifecycle -------------------------------------------------------------------

    def _ensure_started(self) -> None:
        with self._guard:
            if self._thread is not None and self._thread.is_alive():
                return
            self._ready.clear()
            self._start_error = None
            self._thread = threading.Thread(
                target=self._run_loop, name="ledger-mcp", daemon=True
            )
            self._thread.start()

        if not self._ready.wait(timeout=self._timeout):
            raise LedgerUnavailableError(
                f"the {self.name} ledger server did not become ready within {self._timeout:.0f}s"
            )
        if self._start_error is not None:
            raise LedgerUnavailableError(
                f"could not connect to the ledger server: {self._start_error}"
            )

    def _child_environment(self) -> dict[str, str]:
        """Environment for the spawned server.

        The MCP SDK deliberately does **not** hand a child the parent's environment -- it
        starts from a minimal safe set, which is the right default for a protocol that runs
        arbitrary third-party servers. It does mean that our own configuration has to be
        passed on explicitly: without this the server would happily start and write to its
        *default* ledger path rather than the configured one, and nothing would look broken
        until someone went looking for the file.
        """
        from mcp.client.stdio import get_default_environment

        from parking_bot.config import get_settings

        settings = get_settings()
        inherited = {
            "LEDGER_PATH": str(settings.ledger_path),
            "LEDGER_ROOT": str(settings.ledger_root),
            "LEDGER_MAX_BYTES": str(settings.ledger_max_bytes),
        }
        if self._env:
            inherited.update(self._env)

        # Merge rather than replace: the child is a Python process and still needs PATH, and
        # on Windows SYSTEMROOT, to start at all.
        return {**get_default_environment(), **inherited}

    def _run_loop(self) -> None:
        try:
            asyncio.run(self._serve())
        except Exception as exc:  # noqa: BLE001 - reported to the caller via _start_error
            logger.warning("ledger MCP session ended: %s", exc)
            self._start_error = exc
            self._ready.set()

    async def _serve(self) -> None:
        """Own the connection for its whole life, and process jobs one at a time."""
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async with AsyncExitStack() as stack:
            if self._transport == "http":
                from mcp.client.streamable_http import streamablehttp_client

                headers = (
                    {"Authorization": f"Bearer {self._auth_token}"} if self._auth_token else {}
                )
                read, write, _ = await stack.enter_async_context(
                    streamablehttp_client(self._url, headers=headers)
                )
            else:
                params = StdioServerParameters(
                    command=self._command[0],
                    args=self._command[1:],
                    env=self._child_environment(),
                    cwd=str(Path(__file__).resolve().parents[3]),
                )
                read, write = await stack.enter_async_context(stdio_client(params))

            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            logger.info("connected to the ledger MCP server over %s", self._transport)
            self._ready.set()

            loop = asyncio.get_running_loop()
            while True:
                job = await loop.run_in_executor(None, self._jobs.get)
                if job is _SHUTDOWN:
                    return

                work, future = job
                if future.cancelled():
                    continue
                try:
                    future.set_result(await work(session))
                except Exception as exc:  # noqa: BLE001 - handed to the caller
                    future.set_exception(exc)

    def _submit(self, work: Callable[[Any], Awaitable[Any]]) -> Any:
        self._ensure_started()
        future: Future = Future()
        self._jobs.put((work, future))
        try:
            return future.result(timeout=self._timeout)
        except TimeoutError as exc:
            raise LedgerUnavailableError(
                f"the ledger server did not answer within {self._timeout:.0f}s"
            ) from exc

    def close(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._jobs.put(_SHUTDOWN)
            self._thread.join(timeout=5)
        self._thread = None
        self._ready.clear()

    # --- calls -----------------------------------------------------------------------

    def record(self, entry: LedgerEntry) -> LedgerResult:
        arguments = {
            "reference": entry.reference,
            "name": entry.name,
            "car_number": entry.car_number,
            "starts_at": entry.starts_at.isoformat(),
            "ends_at": entry.ends_at.isoformat(),
            "approved_at": entry.approved_at.isoformat(),
        }

        async def work(session):
            return await session.call_tool("record_confirmed_reservation", arguments)

        try:
            raw = self._submit(work)
        except LedgerUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalised for the caller
            # A broken session must not be reused; the next call reconnects.
            self.close()
            raise LedgerUnavailableError(f"ledger call failed: {exc}") from exc

        payload = _payload(raw)
        if payload.get("error"):
            # A validation error is the caller's fault and will fail identically on retry, so
            # it is reported as a result rather than as an outage.
            return LedgerResult(
                written=False,
                reference=entry.reference,
                line=entry.render(),
                detail=str(payload["error"]),
            )

        return LedgerResult(
            written=bool(payload.get("written")),
            reference=payload.get("reference", entry.reference),
            line=payload.get("line", entry.render()),
            duplicate=bool(payload.get("duplicate")),
            total_entries=int(payload.get("total_entries", 0)),
            detail=str(payload.get("detail", "")),
        )

    def health(self) -> dict[str, Any]:
        async def work(session):
            return await session.call_tool("ledger_stats", {})

        try:
            payload = _payload(self._submit(work))
        except Exception as exc:  # noqa: BLE001 - health must never raise
            return {"backend": self.name, "ok": False, "detail": str(exc)}
        return {"backend": self.name, "ok": True, **payload}


def _payload(result: Any) -> dict[str, Any]:
    """Pull the tool's structured output back out of an MCP result."""
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        # FastMCP wraps a bare (non-object) return value under "result".
        return structured.get("result", structured) if len(structured) == 1 else structured

    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    return {"error": "the ledger server returned nothing readable"}


# --- factory --------------------------------------------------------------------------


_default_client: LedgerClient | None = None


def build_client(backend: str | None = None) -> LedgerClient:
    from parking_bot.config import get_settings

    settings = get_settings()
    backend = backend or settings.ledger_backend

    if backend == "off":
        return DisabledLedgerClient()
    if backend == "direct":
        return DirectLedgerClient()
    if backend in ("stdio", "http"):
        return McpLedgerClient(
            transport=backend,
            url=settings.mcp_url,
            auth_token=settings.mcp_auth_token,
            timeout=settings.ledger_timeout_seconds,
        )

    raise ValueError(f"unknown LEDGER_BACKEND {backend!r}")


def get_ledger_client() -> LedgerClient:
    global _default_client
    if _default_client is None:
        _default_client = build_client()
    return _default_client


def set_ledger_client(client: LedgerClient) -> None:
    global _default_client
    _default_client = client


def reset_ledger_client() -> None:
    global _default_client
    if _default_client is not None:
        # Teardown must not raise: this runs between tests and at shutdown, where an error
        # from a already-dead subprocess would mask whatever actually went wrong.
        with contextlib.suppress(Exception):
            _default_client.close()
    _default_client = None
