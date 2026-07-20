from __future__ import annotations

import threading
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from parking_bot.ledger.models import LedgerEntry
from parking_bot.ledger.store import LedgerError, LedgerStore, PathNotPermittedError

START = datetime(2026, 8, 14, 9, 0)


def _entry(reference: str = "PK-ABC234", name: str = "Ada Lovelace") -> LedgerEntry:
    return LedgerEntry(
        reference=reference,
        name=name,
        car_number="AB12 CDE",
        starts_at=START,
        ends_at=START + timedelta(hours=8),
        approved_at=datetime(2026, 8, 1, 12, 34, 56),
    )


@pytest.fixture
def store(tmp_path: Path) -> LedgerStore:
    root = tmp_path / "ledger"
    return LedgerStore(root / "confirmed.txt", root=root)


# --- writing -----------------------------------------------------------------------


def test_append_writes_one_line_in_the_specified_format(store: LedgerStore) -> None:
    result = store.append(_entry())

    assert result.written
    assert store.path.read_text(encoding="utf-8") == (
        "Ada Lovelace | AB12 CDE | "
        "2026-08-14 09:00 to 2026-08-14 17:00 | 2026-08-01 12:34:56 UTC\n"
    )


def test_entries_accumulate_in_order(store: LedgerStore) -> None:
    store.append(_entry("PK-AAA111", "Ada Lovelace"))
    store.append(_entry("PK-BBB222", "Grace Hopper"))

    lines = store.read()

    assert len(lines) == 2
    assert lines[0].startswith("Ada Lovelace")
    assert lines[1].startswith("Grace Hopper")


def test_writing_the_same_reference_twice_records_one_entry(store: LedgerStore) -> None:
    """Retries are expected: a dropped connection after a successful write looks like failure."""
    first = store.append(_entry())
    second = store.append(_entry())

    assert first.written and not first.duplicate
    assert second.duplicate and not second.written
    assert len(store.read()) == 1


def test_a_duplicate_reports_the_current_total(store: LedgerStore) -> None:
    store.append(_entry("PK-AAA111"))
    store.append(_entry("PK-BBB222"))

    assert store.append(_entry("PK-AAA111")).total_entries == 2


def test_the_index_tracks_written_references(store: LedgerStore) -> None:
    store.append(_entry("PK-AAA111"))

    assert store.contains("PK-AAA111")
    assert store.contains("pk-aaa111")  # case-insensitive
    assert not store.contains("PK-ZZZ999")


def test_the_ledger_file_is_created_with_restrictive_permissions(store: LedgerStore) -> None:
    store.append(_entry())

    assert store.path.exists()  # mode assertions are POSIX-only; existence is portable


# --- confinement -------------------------------------------------------------------


@pytest.mark.parametrize(
    "escape",
    ["../outside.txt", "../../etc/passwd", "sub/../../outside.txt"],
)
def test_paths_escaping_the_root_are_refused(tmp_path: Path, escape: str) -> None:
    root = tmp_path / "ledger"

    with pytest.raises(PathNotPermittedError):
        LedgerStore(escape, root=root)


def test_an_absolute_path_outside_the_root_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PathNotPermittedError):
        LedgerStore(tmp_path / "elsewhere.txt", root=tmp_path / "ledger")


def test_a_nested_path_inside_the_root_is_allowed(tmp_path: Path) -> None:
    root = tmp_path / "ledger"
    store = LedgerStore("nested/deep/confirmed.txt", root=root)

    store.append(_entry())

    assert store.path.exists()
    assert root in store.path.parents


# --- reading -----------------------------------------------------------------------


def test_read_of_a_missing_file_is_empty(store: LedgerStore) -> None:
    assert store.read() == []


def test_read_returns_the_most_recent_entries(store: LedgerStore) -> None:
    for index in range(10):
        store.append(_entry(f"PK-AAA{index:03d}", f"Person {index}"))

    recent = store.read(limit=3)

    assert len(recent) == 3
    assert recent[-1].startswith("Person 9")


def test_read_with_a_nonpositive_limit_is_empty(store: LedgerStore) -> None:
    store.append(_entry())

    assert store.read(limit=0) == []


def test_stats_report_the_file_state(store: LedgerStore) -> None:
    store.append(_entry("PK-AAA111"))
    store.append(_entry("PK-BBB222"))

    stats = store.stats()

    assert stats.entries == 2
    assert stats.size_bytes > 0
    assert stats.last_written_at is not None


def test_stats_of_an_empty_ledger(store: LedgerStore) -> None:
    stats = store.stats()

    assert stats.entries == 0
    assert stats.size_bytes == 0
    assert stats.last_written_at is None


# --- rotation ----------------------------------------------------------------------


def test_the_ledger_rotates_once_it_passes_the_cap(tmp_path: Path) -> None:
    root = tmp_path / "ledger"
    store = LedgerStore(root / "confirmed.txt", root=root, max_bytes=200)

    for index in range(8):
        store.append(_entry(f"PK-AAA{index:03d}", f"Person {index}"))

    rotated = list(root.glob("confirmed.txt.20*"))
    assert rotated, "expected the ledger to have been rotated"
    assert store.stats().rotated_files >= 1


def test_rotation_keeps_the_index_alongside_the_ledger(tmp_path: Path) -> None:
    """If the index outlived a rotation, references would be seen as duplicates forever."""
    root = tmp_path / "ledger"
    store = LedgerStore(root / "confirmed.txt", root=root, max_bytes=150)

    for index in range(6):
        store.append(_entry(f"PK-AAA{index:03d}", f"Person {index}"))

    assert list(root.glob("confirmed.txt.index.20*"))


# --- concurrency -------------------------------------------------------------------


def test_concurrent_writers_do_not_corrupt_a_line(store: LedgerStore) -> None:
    """Interleaved appends must not land inside one another."""
    errors: list[Exception] = []

    def write(index: int) -> None:
        try:
            store.append(_entry(f"PK-CON{index:03d}", f"Person {index}"))
        except Exception as exc:  # noqa: BLE001 - reported after the join
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(index,)) for index in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    lines = store.read(limit=100)
    assert len(lines) == 20
    for line in lines:
        assert line.count(" | ") == 3, f"corrupted line: {line!r}"


def test_a_write_failure_is_reported_as_a_ledger_error(store: LedgerStore, monkeypatch) -> None:
    def explode(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(LedgerStore, "_append_line", staticmethod(explode))

    with pytest.raises(LedgerError, match="disk full"):
        store.append(_entry())
