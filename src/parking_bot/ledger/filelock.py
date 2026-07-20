"""A cross-platform advisory file lock.

The ledger can be written by more than one writer at a time -- the API process, a second
worker, or an MCP client connected over HTTP -- and two appends interleaving mid-line would
corrupt an entry. ``O_APPEND`` is atomic for small writes on POSIX but gives no such guarantee
on Windows, and the read-modify-write of the dedupe index is not atomic anywhere.

An in-process ``threading.Lock`` is not enough: the whole point is that the writers may be
different processes. So this takes an OS-level lock on a sidecar file, using ``fcntl`` on POSIX
and ``msvcrt`` on Windows, plus a process-local lock so that two threads in one process
serialise before they reach the OS call (``msvcrt`` locks are per-file-handle, and a second
thread in the same process would otherwise sail past).

Deliberately not a dependency on ``portalocker`` or ``filelock``: twenty lines of stdlib is
easier to audit than a package, and this is on the security-critical path.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:  # pragma: no cover - platform dependent
    import msvcrt
else:  # pragma: no cover - platform dependent
    import fcntl

#: Give up rather than hang forever if another writer wedges.
DEFAULT_TIMEOUT_SECONDS = 10.0
_RETRY_INTERVAL = 0.05

#: One lock object per lock path, shared by every thread in this process.
_process_locks: dict[str, threading.Lock] = {}
_registry_guard = threading.Lock()


class LockTimeout(TimeoutError):
    """Raised when the lock could not be acquired within the timeout."""


def _process_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _registry_guard:
        if key not in _process_locks:
            _process_locks[key] = threading.Lock()
        return _process_locks[key]


def _acquire_os_lock(handle, timeout: float) -> None:
    """Block until the OS lock is held, or raise :class:`LockTimeout`."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            if IS_WINDOWS:  # pragma: no cover - platform dependent
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:  # pragma: no cover - platform dependent
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise LockTimeout(
                    f"could not acquire the ledger lock within {timeout:.0f}s; "
                    "another writer may have stalled"
                ) from None
            time.sleep(_RETRY_INTERVAL)


def _release_os_lock(handle) -> None:
    try:
        if IS_WINDOWS:  # pragma: no cover - platform dependent
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:  # pragma: no cover - platform dependent
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        # The handle is closed immediately after, which releases the lock anyway. Raising
        # here would mask whatever the caller was doing inside the block.
        pass


@contextmanager
def file_lock(
    target: Path, *, timeout: float = DEFAULT_TIMEOUT_SECONDS
) -> Iterator[None]:
    """Hold an exclusive lock for the duration of the block.

    The lock is taken on ``<target>.lock`` rather than on the ledger itself, so that rotating
    or replacing the ledger never invalidates a held lock.
    """
    lock_path = target.with_name(target.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    process_lock = _process_lock_for(lock_path)
    if not process_lock.acquire(timeout=timeout):
        raise LockTimeout(f"another thread held the ledger lock for more than {timeout:.0f}s")

    handle = None
    try:
        # Not a `with`: the handle has to stay open across the yield below, for as long as the
        # caller holds the lock. It is closed in the outer `finally`.
        handle = open(lock_path, "a+b")  # noqa: SIM115
        # A byte must exist for msvcrt to lock a range.
        if os.fstat(handle.fileno()).st_size == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)

        _acquire_os_lock(handle, timeout)
        try:
            yield
        finally:
            _release_os_lock(handle)
    finally:
        if handle is not None:
            handle.close()
        process_lock.release()
