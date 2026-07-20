"""Authentication and rate limiting for the MCP server's HTTP transport.

Only the HTTP transport needs this. Over stdio the server is a child process speaking down a
pipe its parent owns: there is no port to reach, and anyone who could send it a message could
already read the ledger file directly. Adding a token there would be theatre.

Over HTTP the server is a network service that writes to disk, so it gets a bearer token
compared in constant time, a per-client request budget, and a refusal to start at all without
a token configured.
"""

from __future__ import annotations

import logging
import secrets
import time
from collections import defaultdict, deque

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

#: Paths served without a token, so an orchestrator can check liveness.
PUBLIC_PATHS = frozenset({"/health"})


class MissingTokenError(RuntimeError):
    """Raised when the HTTP transport is started without a token configured."""


class BearerTokenMiddleware:
    """Rejects any request that does not present the expected bearer token."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        if not token:
            raise MissingTokenError(
                "the MCP HTTP transport requires MCP_AUTH_TOKEN to be set; "
                "refusing to serve an unauthenticated write endpoint"
            )
        self._app = app
        self._token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        request = Request(scope, receive)
        if request.url.path in PUBLIC_PATHS:
            await self._app(scope, receive, send)
            return

        if not self._authorised(request):
            # No detail about why. Distinguishing "no header" from "wrong token" tells an
            # attacker which half they got right.
            logger.warning(
                "rejected an unauthorised MCP request to %s from %s",
                request.url.path,
                request.client.host if request.client else "unknown",
            )
            response = JSONResponse({"error": "unauthorized"}, status_code=401)
            await response(scope, receive, send)
            return

        await self._app(scope, receive, send)

    def _authorised(self, request: Request) -> bool:
        header = request.headers.get("authorization", "")
        scheme, _, presented = header.partition(" ")
        if scheme.lower() != "bearer" or not presented:
            return False
        # compare_digest, not ==: a plain comparison short-circuits on the first wrong byte
        # and leaks the token a character at a time to anyone timing the response.
        return secrets.compare_digest(presented.strip(), self._token)


class RateLimitMiddleware:
    """A sliding-window request budget per client.

    Bounds the damage from a leaked token and stops a buggy client from filling the disk. In
    memory and per process: for a single-node service that is proportionate, and anything
    larger wants a shared counter rather than a bigger version of this.
    """

    def __init__(self, app: ASGIApp, requests_per_minute: int = 120) -> None:
        self._app = app
        self._limit = max(1, requests_per_minute)
        self._window = 60.0
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        request = Request(scope, receive)
        if request.url.path in PUBLIC_PATHS:
            await self._app(scope, receive, send)
            return

        client = request.client.host if request.client else "unknown"
        if not self._allow(client):
            logger.warning("rate limited %s on the MCP transport", client)
            response = JSONResponse(
                {"error": "rate limit exceeded"},
                status_code=429,
                headers={"retry-after": "60"},
            )
            await response(scope, receive, send)
            return

        await self._app(scope, receive, send)

    def _allow(self, client: str) -> bool:
        now = time.monotonic()
        hits = self._hits[client]
        while hits and now - hits[0] > self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            return False
        hits.append(now)
        return True
