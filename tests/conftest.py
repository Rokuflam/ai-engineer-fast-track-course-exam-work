"""Shared fixtures.

The suite never loads the real sentence-transformers model. Doing so would make every run
download ~90 MB and take seconds per test, and would tie CI to network access. In its place is
a deterministic hashed bag-of-words embedding: it is not semantic, but it *is* lexical, so
documents that share vocabulary with a query really do rank higher. That is enough to exercise
ranking, clearance filtering, and over-fetch, which is what these tests are about.

Retrieval *quality* is a different question and is measured with the real model by
``python -m parking_bot.evaluation.run_eval``.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from parking_bot.admin_agent.agent import reset_admin_agent
from parking_bot.admin_agent.assistant import reset_admin_assistant
from parking_bot.admin_agent.service import AdminService, reset_admin_service, set_admin_service
from parking_bot.agent.service import reset_chat_service
from parking_bot.config import get_settings
from parking_bot.db.database import create_schema, seed
from parking_bot.escalation.channels import InboxChannel, reset_channel, set_channel
from parking_bot.ledger.client import DirectLedgerClient, reset_ledger_client
from parking_bot.ledger.store import LedgerStore, reset_ledger_store
from parking_bot.orchestration.service import reset_pipeline_service
from parking_bot.retrieval.documents import load_and_split
from parking_bot.retrieval.retriever import KnowledgeBaseRetriever, reset_retriever
from parking_bot.retrieval.vector_store import add_documents, get_vector_store, reset_memory_stores

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DIMENSIONS = 512


class HashingEmbeddings(Embeddings):
    """Deterministic hashed bag-of-words vectors. No model, no network, no randomness."""

    def __init__(self, dimensions: int = _DIMENSIONS) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _ledger_store_for(tmp_path: Path) -> LedgerStore:
    root = tmp_path / "ledger"
    return LedgerStore(root / "confirmed-reservations.txt", root=root)


def _reset_singletons() -> None:
    """Clear every process-wide cache the modules hold.

    Each of these exists so production code builds an expensive thing once. In a test run they
    would leak a database path, a channel, or a stubbed model from one test into the next.
    """
    get_settings.cache_clear()
    reset_memory_stores()
    reset_retriever()
    reset_channel()
    reset_admin_service()
    reset_admin_agent()
    reset_admin_assistant()
    reset_ledger_client()
    reset_ledger_store()
    reset_pipeline_service()
    reset_chat_service()


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point every test at a throwaway database, the in-process store, and the inbox channel."""
    monkeypatch.setenv("VECTOR_STORE", "memory")
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "parking.db"))
    monkeypatch.setenv("CHECKPOINT_PATH", str(tmp_path / "checkpoints.db"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    monkeypatch.setenv("ADMIN_CHANNEL", "inbox")
    monkeypatch.setenv("ADMIN_CALLBACK_TOKEN", "")
    # "direct" rather than "stdio": spawning an MCP subprocess per test would dominate the
    # run time. The MCP transport itself is covered by its own tests, which do spawn one.
    monkeypatch.setenv("LEDGER_BACKEND", "direct")
    monkeypatch.setenv("LEDGER_ROOT", str(tmp_path / "ledger"))
    monkeypatch.setenv("LEDGER_PATH", str(tmp_path / "ledger" / "confirmed-reservations.txt"))

    _reset_singletons()
    yield
    _reset_singletons()


@pytest.fixture
def embeddings() -> HashingEmbeddings:
    return HashingEmbeddings()


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    """An in-memory database with the schema created and reference data loaded."""
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    create_schema(connection)
    seed(connection)
    connection.commit()
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def empty_conn() -> Iterator[sqlite3.Connection]:
    """Schema only, no reference data."""
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    create_schema(connection)
    connection.commit()
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def seeded_file_db(tmp_path: Path) -> Path:
    """A file-backed database, for code paths that open their own connection."""
    from parking_bot.db.database import init_db

    init_db()
    return get_settings().sqlite_path


@pytest.fixture
def indexed_store(embeddings: HashingEmbeddings):
    """An in-process vector store holding the whole corpus, internal documents included."""
    store = get_vector_store(backend="memory", collection="test", embeddings=embeddings,
                             drop_old=True)
    add_documents(store, load_and_split())
    return store


@pytest.fixture
def retriever(indexed_store) -> KnowledgeBaseRetriever:
    return KnowledgeBaseRetriever(indexed_store)


# --- escalation -------------------------------------------------------------------


class TemplateOnlyAgent:
    """An admin agent with no model, so briefings and parsing take the deterministic path.

    Tests that care about the model paths inject their own stub; everything else should not
    depend on what a language model happens to say.
    """

    def __new__(cls):
        from parking_bot.admin_agent.agent import AdminAgent

        agent = AdminAgent(model=None)
        agent._model_failed = True  # skip the build attempt entirely
        return agent


@pytest.fixture
def inbox() -> InboxChannel:
    """Install the in-process channel and hand it back for assertions."""
    channel = InboxChannel()
    set_channel(channel)
    return channel


@pytest.fixture
def ledger_store(tmp_path: Path) -> LedgerStore:
    """A ledger confined to the test's own directory."""
    return _ledger_store_for(tmp_path)


@pytest.fixture
def admin_service(seeded_file_db, inbox: InboxChannel, ledger_store: LedgerStore) -> AdminService:
    """A model-free admin service, also installed as the process default.

    Installing it matters: the admin tools and the API routes reach for
    ``get_admin_service()``, and without this they would build one that tries to talk to
    Anthropic and to spawn an MCP subprocess.
    """
    service = AdminService(
        agent=TemplateOnlyAgent(),
        channel=inbox,
        ledger=DirectLedgerClient(ledger_store),
    )
    set_admin_service(service)
    return service


class BookingChatService:
    """A chat service that books whenever the message mentions booking.

    Stands in for the RAG agent in pipeline tests: the orchestration cares only that a turn
    either did or did not produce a reservation, and driving a real model to reach that state
    would make these tests slow and non-deterministic.
    """

    def __init__(self, seeded_file_db=None) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def chat(self, message: str, thread_id: str | None = None):
        from datetime import datetime, timedelta

        from parking_bot.agent.service import ChatReply, ToolInvocation
        from parking_bot.agent.tools import submit_reservation

        self.calls.append((message, thread_id))

        if "book" not in message.lower():
            return ChatReply(
                reply="Riverside is open 24 hours a day.",
                thread_id=thread_id or "t",
                latency_ms=1.0,
            )

        start = datetime.now().replace(microsecond=0) + timedelta(days=7)
        output = submit_reservation.invoke(
            {
                "site": "Riverside",
                "first_name": "Ada",
                "last_name": "Lovelace",
                "plate": "AB12 CDE",
                "starts_at": start.isoformat(timespec="minutes"),
                "ends_at": (start + timedelta(hours=8)).isoformat(timespec="minutes"),
            }
        )
        return ChatReply(
            reply="Submitted for review.",
            thread_id=thread_id or "t",
            latency_ms=1.0,
            tools_used=[ToolInvocation("submit_reservation", {}, output)],
        )

    def history(self, thread_id: str):
        return []


@pytest.fixture
def booking_chat(seeded_file_db) -> BookingChatService:
    return BookingChatService()


@pytest.fixture
def pipeline_service(admin_service, booking_chat: BookingChatService):
    """The unified pipeline, wired to stubs for the model and the channel."""
    from parking_bot.orchestration.service import PipelineService, set_pipeline_service

    service = PipelineService(chat_service=booking_chat, admin_service=admin_service)
    set_pipeline_service(service)
    return service


@pytest.fixture
def reservation(seeded_file_db):
    """A pending reservation, eight hours long, starting a week from now."""
    from datetime import UTC, datetime, timedelta

    from parking_bot.db import repository as repo
    from parking_bot.db.database import session
    from parking_bot.db.models import ReservationRequest

    start = datetime.now(UTC).replace(tzinfo=None, microsecond=0) + timedelta(days=7)
    with session() as conn:
        return repo.create_reservation(
            conn,
            ReservationRequest(
                lot_code="RIVERSIDE",
                first_name="Ada",
                last_name="Lovelace",
                plate="AB12 CDE",
                starts_at=start,
                ends_at=start + timedelta(hours=8),
            ),
        )
