from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from parking_bot.ledger.filelock import LockTimeout, file_lock


def test_the_lock_can_be_taken_and_released(tmp_path: Path) -> None:
    target = tmp_path / "ledger.txt"

    with file_lock(target):
        pass

    with file_lock(target):  # a second acquisition must succeed
        pass


def test_the_lock_file_sits_beside_the_target(tmp_path: Path) -> None:
    """Locking a sidecar means rotating the ledger never invalidates a held lock."""
    target = tmp_path / "ledger.txt"

    with file_lock(target):
        assert (tmp_path / "ledger.txt.lock").exists()


def test_the_lock_serialises_threads(tmp_path: Path) -> None:
    target = tmp_path / "ledger.txt"
    order: list[str] = []

    def worker(name: str) -> None:
        with file_lock(target):
            order.append(f"{name}-in")
            time.sleep(0.05)
            order.append(f"{name}-out")

    threads = [threading.Thread(target=worker, args=(str(i),)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    # Every in must be immediately followed by its own out; interleaving means no exclusion.
    for index in range(0, len(order), 2):
        assert order[index].split("-")[0] == order[index + 1].split("-")[0]


def test_a_held_lock_times_out_rather_than_hanging(tmp_path: Path) -> None:
    """A wedged writer must not block the service for ever."""
    target = tmp_path / "ledger.txt"
    holding = threading.Event()
    release = threading.Event()

    def holder() -> None:
        with file_lock(target):
            holding.set()
            release.wait(timeout=5)

    thread = threading.Thread(target=holder)
    thread.start()
    holding.wait(timeout=5)

    try:
        with pytest.raises(LockTimeout), file_lock(target, timeout=0.2):
            pass
    finally:
        release.set()
        thread.join()


def test_the_lock_is_released_when_the_block_raises(tmp_path: Path) -> None:
    target = tmp_path / "ledger.txt"

    with pytest.raises(RuntimeError), file_lock(target):
        raise RuntimeError("boom")

    with file_lock(target, timeout=1):  # must not still be held
        pass


def test_the_parent_directory_is_created(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "deep" / "ledger.txt"

    with file_lock(target):
        assert target.parent.is_dir()
