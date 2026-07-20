"""The channel contract.

A channel is only responsible for carrying a message to a human and bringing a reply back. It
does not know what an approval means, never touches the reservation, and cannot decide
anything -- so adding a Slack or Teams channel later is one file, not a refactor.

Two directions, and they are independent. ``send`` is always pull-free and synchronous.
Replies arrive either by polling (email) or by being pushed to the API (REST), which is why
``poll`` is allowed to return nothing at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from parking_bot.escalation.models import ChannelMessage


@dataclass
class DeliveryResult:
    delivered: bool
    detail: str = ""

    @classmethod
    def ok(cls, detail: str = "") -> DeliveryResult:
        return cls(delivered=True, detail=detail)

    @classmethod
    def failed(cls, detail: str) -> DeliveryResult:
        return cls(delivered=False, detail=detail)


@dataclass
class InboundReply:
    """Something a human sent back. ``request_id`` may be absent if we could not match it."""

    body: str
    sender: str = ""
    request_id: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class NotificationChannel(Protocol):
    """What every channel must provide."""

    name: str

    def send(self, message: ChannelMessage) -> DeliveryResult:
        """Deliver an approval request to the administrator."""
        ...

    def poll(self) -> list[InboundReply]:
        """Collect replies. Push-based channels return an empty list."""
        ...


class ChannelError(RuntimeError):
    """Raised for configuration problems, not for transient delivery failures."""
