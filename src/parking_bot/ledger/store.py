"""The ledger file itself: where confirmed reservations are durably recorded.

This is the only code that touches the file, and it is shared by both write paths -- the MCP
server calls it, and so does the in-process fallback -- so the guarantees hold whichever is
configured.

Four properties it has to provide:

* **Confinement.** The path is resolved and checked to sit inside a configured data directory,
  so a caller cannot talk the server into writing to ``../../etc/something``.
* **Serialisation.** Writers may be separate processes, so an OS-level lock guards both the
  append and the read-modify-write of the dedupe index.
* **Durability.** ``flush`` then ``fsync``: a confirmed reservation the customer has been told
  about must not evaporate in a power cut.
* **Idempotency.** The same reference written twice produces one entry. Retries are expected
  -- a dropped connection after a successful write is indistinguishable from a failure -- so
  retrying must be safe.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from parking_bot.ledger.filelock import file_lock
from parking_bot.ledger.models import LedgerEntry, LedgerResult

logger = logging.getLogger(__name__)

#: Rotate rather than grow without bound.
DEFAULT_MAX_BYTES = 5 * 1024 * 1024

#: A reference is written to the sidecar index; this is the shape we accept back out of it.
_REFERENCE_RE = re.compile(r"^[A-Z0-9-]{3,32}$")


class LedgerError(RuntimeError):
    """Raised when the ledger cannot be written to."""


class PathNotPermittedError(LedgerError):
    """Raised when a requested path escapes the configured data directory."""


@dataclass(frozen=True)
class LedgerStats:
    path: str
    entries: int
    size_bytes: int
    last_written_at: datetime | None
    rotated_files: int


class LedgerStore:
    """Append-only store for confirmed reservations.

    ``root`` is the boundary: every path this instance touches is required to resolve inside
    it. Construct one per process and reuse it; it holds no mutable state of its own.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        root: Path | str | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        self._root = Path(root).resolve() if root else Path(path).resolve().parent
        self._path = self._confine(Path(path))
        self._max_bytes = max_bytes
        self._path.parent.mkdir(parents=True, exist_ok=True)

    # --- paths ----------------------------------------------------------------------

    def _confine(self, candidate: Path) -> Path:
        """Resolve a path and refuse it if it leaves the root.

        ``resolve()`` collapses ``..`` and follows symlinks, so this catches both traversal
        and a symlink planted inside the data directory pointing somewhere else.
        """
        self._root.mkdir(parents=True, exist_ok=True)
        resolved = (self._root / candidate).resolve() if not candidate.is_absolute() else (
            candidate.resolve()
        )
        if resolved != self._root and self._root not in resolved.parents:
            raise PathNotPermittedError(
                f"{candidate} resolves outside the permitted data directory {self._root}"
            )
        return resolved

    @property
    def path(self) -> Path:
        return self._path

    @property
    def index_path(self) -> Path:
        """Sidecar file of written references.

        Kept beside the ledger rather than inside it because the entry format is fixed by the
        specification at four fields; a fifth would break the contract, and parsing the name
        back out to identify an entry would be ambiguous.
        """
        return self._path.with_name(self._path.name + ".index")

    # --- writing ---------------------------------------------------------------------

    def append(self, entry: LedgerEntry) -> LedgerResult:
        """Write one entry. Idempotent on ``entry.reference``."""
        line = entry.render()

        try:
            with file_lock(self._path):
                if entry.reference in self._read_index():
                    logger.info("ledger already contains %s; not writing again", entry.reference)
                    return LedgerResult(
                        written=False,
                        reference=entry.reference,
                        line=line,
                        duplicate=True,
                        total_entries=self._count_unlocked(),
                        detail="already recorded",
                    )

                self._rotate_if_needed()
                self._append_line(self._path, line)
                self._append_line(self.index_path, entry.reference)
                total = self._count_unlocked()
        except OSError as exc:
            raise LedgerError(f"could not write to {self._path}: {exc}") from exc

        logger.info("recorded %s in the ledger", entry.reference)
        return LedgerResult(
            written=True,
            reference=entry.reference,
            line=line,
            total_entries=total,
            detail=f"written to {self._path.name}",
        )

    @staticmethod
    def _append_line(path: Path, text: str) -> None:
        """Append durably: O_APPEND, then flush and fsync before returning."""
        # Opening with O_APPEND makes the seek-and-write a single atomic step at the OS level,
        # so even a writer that bypassed the lock could not land inside another's line.
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            with os.fdopen(descriptor, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(text + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            # fdopen takes ownership of the descriptor on success; close it ourselves only if
            # it never got that far.
            with contextlib.suppress(OSError):
                os.close(descriptor)
            raise

    def _rotate_if_needed(self) -> None:
        """Move the ledger aside once it passes the size cap. Caller holds the lock."""
        if not self._path.exists() or self._path.stat().st_size < self._max_bytes:
            return

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        rotated = _free_name(self._path, stamp)
        self._path.rename(rotated)

        # The index has to move with the ledger. If it stayed behind, every reference in it
        # would be treated as already written and no rotated-away customer could ever be
        # recorded again.
        if self.index_path.exists():
            self.index_path.rename(_free_name(self.index_path, rotated.suffix.lstrip(".")))

        logger.info("rotated the ledger to %s", rotated.name)

    # --- reading ---------------------------------------------------------------------

    def _read_index(self) -> set[str]:
        """References already written. Caller holds the lock."""
        if not self.index_path.exists():
            return set()
        try:
            text = self.index_path.read_text(encoding="utf-8")
        except OSError as exc:  # pragma: no cover - unreadable index
            logger.warning("could not read the ledger index: %s", exc)
            return set()
        return {
            line.strip()
            for line in text.splitlines()
            if _REFERENCE_RE.match(line.strip())
        }

    def _count_unlocked(self) -> int:
        if not self._path.exists():
            return 0
        with self._path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())

    def read(self, limit: int = 50) -> list[str]:
        """The most recent entries, oldest first within the returned window."""
        if limit <= 0:
            return []
        if not self._path.exists():
            return []
        with file_lock(self._path), self._path.open(encoding="utf-8") as handle:
            lines = [line.rstrip("\n") for line in handle if line.strip()]
        return lines[-limit:]

    def contains(self, reference: str) -> bool:
        with file_lock(self._path):
            return reference.strip().upper() in self._read_index()

    def stats(self) -> LedgerStats:
        with file_lock(self._path):
            exists = self._path.exists()
            return LedgerStats(
                path=str(self._path),
                entries=self._count_unlocked(),
                size_bytes=self._path.stat().st_size if exists else 0,
                last_written_at=(
                    datetime.fromtimestamp(self._path.stat().st_mtime, tz=UTC)
                    if exists
                    else None
                ),
                rotated_files=len(list(self._path.parent.glob(f"{self._path.name}.20*"))),
            )


def _free_name(path: Path, stamp: str) -> Path:
    """``<path>.<stamp>``, with a counter appended if that name is taken.

    Two rotations inside the same second would otherwise collide, and on Windows
    ``Path.rename`` onto an existing file raises rather than overwriting -- which would take
    the whole write down. ``replace`` would succeed but silently destroy the earlier archive.
    """
    candidate = path.with_name(f"{path.name}.{stamp}")
    counter = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.{stamp}-{counter}")
        counter += 1
    return candidate


_default_store: LedgerStore | None = None


def get_ledger_store() -> LedgerStore:
    """The process-wide store, built from settings on first use."""
    global _default_store
    if _default_store is None:
        from parking_bot.config import get_settings

        settings = get_settings()
        _default_store = LedgerStore(
            settings.ledger_path,
            root=settings.ledger_root,
            max_bytes=settings.ledger_max_bytes,
        )
    return _default_store


def reset_ledger_store() -> None:
    global _default_store
    _default_store = None
