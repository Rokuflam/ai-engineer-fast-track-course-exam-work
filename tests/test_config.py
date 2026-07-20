from __future__ import annotations

import pytest

from parking_bot.config import Settings, get_settings


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5")
    monkeypatch.setenv("VECTOR_STORE", "memory")
    get_settings.cache_clear()

    settings = get_settings()

    assert settings.llm_model == "claude-sonnet-5"
    assert settings.vector_store == "memory"


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


def test_rejects_unknown_vector_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VECTOR_STORE", "postgres")
    get_settings.cache_clear()

    with pytest.raises(ValueError):
        get_settings()


def test_ensure_dirs_creates_parents(tmp_path) -> None:
    target = tmp_path / "nested" / "deeper" / "parking.db"
    settings = Settings(sqlite_path=target, checkpoint_path=target.with_name("ckpt.db"))

    settings.ensure_dirs()

    assert target.parent.is_dir()
