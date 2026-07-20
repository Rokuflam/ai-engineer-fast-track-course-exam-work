"""Thread-safe lazy initialisation.

Several components are built on first use rather than at import: a graph, a chat model, an MCP
subprocess. The obvious shape --

    if self._thing is None:
        self._thing = build()
    return self._thing

-- is a race. Under concurrent first use, two threads both see ``None`` and both build. For a
stateless object that is merely wasteful; for anything holding state it is a correctness bug,
and a quiet one. The load test found exactly this: four threads each got their own pipeline
with its own checkpointer, so a thread that paused for approval on one graph then asked a
different graph whether it was paused, and was told no.

Double-checked locking fixes it: the fast path stays lock-free once built, and the slow path
takes a lock and re-checks.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")


class Lazy(Generic[T]):
    """A value built once, on first access, safely under concurrency."""

    __slots__ = ("_factory", "_lock", "_value")

    def __init__(self, factory: Callable[[], T]) -> None:
        self._factory = factory
        self._lock = threading.Lock()
        self._value: T | None = None

    def get(self) -> T:
        # Fast path: already built, no lock. Assignment to _value is atomic, so a reader
        # either sees None or the finished object -- never a half-built one.
        if self._value is not None:
            return self._value
        with self._lock:
            if self._value is None:  # re-check: another thread may have built it meanwhile
                self._value = self._factory()
            return self._value

    def set(self, value: T | None) -> None:
        with self._lock:
            self._value = value

    def reset(self) -> None:
        self.set(None)

    @property
    def built(self) -> bool:
        return self._value is not None
