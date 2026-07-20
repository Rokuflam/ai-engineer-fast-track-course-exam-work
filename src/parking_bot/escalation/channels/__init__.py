"""Channel registry.

One process-wide channel, chosen by ``ADMIN_CHANNEL``. The admin panel always works regardless
of which is selected, so a misconfigured mail server degrades the system to "the administrator
has to open the panel" rather than breaking approvals altogether.
"""

from __future__ import annotations

from parking_bot.config import get_settings
from parking_bot.escalation.channels.base import (
    ChannelError,
    DeliveryResult,
    InboundReply,
    NotificationChannel,
)
from parking_bot.escalation.channels.inbox import InboxChannel

__all__ = [
    "ChannelError",
    "DeliveryResult",
    "InboundReply",
    "InboxChannel",
    "NotificationChannel",
    "build_channel",
    "get_channel",
    "reset_channel",
    "set_channel",
]

_channel: NotificationChannel | None = None


def build_channel(name: str | None = None) -> NotificationChannel:
    """Construct a channel by name without caching it."""
    name = name or get_settings().admin_channel

    if name == "inbox":
        return InboxChannel()
    if name == "email":
        from parking_bot.escalation.channels.email import build_email_channel

        return build_email_channel()
    if name == "rest":
        from parking_bot.escalation.channels.rest import build_rest_channel

        return build_rest_channel()

    raise ChannelError(f"unknown ADMIN_CHANNEL {name!r}; expected inbox, email or rest")


def get_channel() -> NotificationChannel:
    """The process-wide channel, built on first use."""
    global _channel
    if _channel is None:
        _channel = build_channel()
    return _channel


def set_channel(channel: NotificationChannel) -> None:
    """Install a channel explicitly. Used by tests and by the API at start-up."""
    global _channel
    _channel = channel


def reset_channel() -> None:
    global _channel
    _channel = None
