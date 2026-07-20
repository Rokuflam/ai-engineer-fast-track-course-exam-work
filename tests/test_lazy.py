"""Thread-safe lazy initialisation.

This exists because of a real bug. Under concurrent first use, an unguarded
``if x is None: x = build()`` let several threads each build their own pipeline, each with its
own checkpointer. A thread that paused for approval on one graph then asked a different graph
whether it was paused and was told no. The load test found it; these tests keep it fixed.
"""

from __future__ import annotations

import contextlib
import threading
import time

from parking_bot.lazy import Lazy


def test_the_value_is_built_on_first_access() -> None:
    lazy: Lazy[str] = Lazy(lambda: "built")

    assert not lazy.built
    assert lazy.get() == "built"
    assert lazy.built


def test_the_factory_runs_only_once() -> None:
    calls = []
    lazy: Lazy[int] = Lazy(lambda: calls.append(1) or len(calls))

    lazy.get()
    lazy.get()
    lazy.get()

    assert len(calls) == 1


def test_concurrent_first_access_yields_one_instance() -> None:
    """The regression test. Every thread must get the same object."""
    barrier = threading.Barrier(16)

    def slow_build() -> object:
        time.sleep(0.02)  # widen the window a naive implementation would race in
        return object()

    lazy: Lazy[object] = Lazy(slow_build)
    seen: list[object] = []
    guard = threading.Lock()

    def worker() -> None:
        barrier.wait()  # release all threads at the same instant
        value = lazy.get()
        with guard:
            seen.append(value)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(seen) == 16
    assert len({id(value) for value in seen}) == 1, "threads received different instances"


def test_the_factory_runs_once_under_contention() -> None:
    barrier = threading.Barrier(12)
    builds = []
    guard = threading.Lock()

    def build() -> object:
        time.sleep(0.01)
        with guard:
            builds.append(1)
        return object()

    lazy: Lazy[object] = Lazy(build)

    def worker() -> None:
        barrier.wait()
        lazy.get()

    threads = [threading.Thread(target=worker) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(builds) == 1


def test_set_installs_an_explicit_value() -> None:
    lazy: Lazy[str] = Lazy(lambda: "built")
    lazy.set("injected")

    assert lazy.get() == "injected"


def test_reset_forces_a_rebuild() -> None:
    counter = iter(range(10))
    lazy: Lazy[int] = Lazy(lambda: next(counter))

    first = lazy.get()
    lazy.reset()
    second = lazy.get()

    assert (first, second) == (0, 1)
    assert not Lazy(lambda: 1).built


def test_a_failing_factory_is_retried_rather_than_cached() -> None:
    """A transient failure must not permanently poison the slot."""
    attempts = []

    def flaky() -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("first attempt fails")
        return "ok"

    lazy: Lazy[str] = Lazy(flaky)

    with contextlib.suppress(RuntimeError):
        lazy.get()

    assert lazy.get() == "ok"
