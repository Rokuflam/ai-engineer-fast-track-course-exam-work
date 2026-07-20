"""In-process channel.

The administrator reads the request in the Streamlit admin panel and clicks a button, so
nothing leaves the machine. This is the default: a demo, a test run, or a first deployment
should not require a mail server to function, and every other channel is an addition to this
one rather than a replacement -- the admin panel keeps working whatever else is configured.

Sent messages are kept so tests and the UI can assert on exactly what the administrator was
shown.
"""

from __future__ import annotations

from parking_bot.escalation.channels.base import DeliveryResult, InboundReply
from parking_bot.escalation.models import ChannelMessage


class InboxChannel:
    """Records messages in memory and accepts replies pushed in by the caller."""

    name = "inbox"

    def __init__(self) -> None:
        self.sent: list[ChannelMessage] = []
        self._replies: list[InboundReply] = []

    def send(self, message: ChannelMessage) -> DeliveryResult:
        self.sent.append(message)
        return DeliveryResult.ok("queued in the admin panel")

    def poll(self) -> list[InboundReply]:
        """Drain anything pushed in since the last call."""
        replies, self._replies = self._replies, []
        return replies

    # --- test and UI helpers -------------------------------------------------------

    def push_reply(self, request_id: str, body: str, sender: str = "administrator") -> None:
        """Simulate the administrator replying, without a network in the way."""
        self._replies.append(InboundReply(body=body, sender=sender, request_id=request_id))

    def last_message(self) -> ChannelMessage | None:
        return self.sent[-1] if self.sent else None

    def clear(self) -> None:
        self.sent.clear()
        self._replies.clear()
