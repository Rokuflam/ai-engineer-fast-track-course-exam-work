"""REST channel: outbound webhook, inbound callback.

For an administrator who lives in another system -- a ticketing queue, an ops dashboard, a
Slack or Teams bridge. We POST the approval request to a URL they own; they POST the decision
back to ``/admin/callback``.

Only the outbound half lives here. The inbound half is an authenticated API route
(:mod:`api.main`), because accepting a decision means checking a shared secret, and that
belongs at the HTTP boundary rather than inside a channel object.
"""

from __future__ import annotations

import logging

import httpx

from parking_bot.config import get_settings
from parking_bot.escalation.channels.base import ChannelError, DeliveryResult, InboundReply
from parking_bot.escalation.models import ChannelMessage

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 15.0


class RestChannel:
    """Posts approval requests to an external endpoint."""

    name = "rest"

    def __init__(self, settings=None, client: httpx.Client | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = client

    def send(self, message: ChannelMessage) -> DeliveryResult:
        settings = self._settings
        url = settings.admin_webhook_url
        if not url:
            return DeliveryResult.failed("ADMIN_WEBHOOK_URL is not configured")

        headers = {"content-type": "application/json"}
        if settings.admin_webhook_token:
            headers["authorization"] = f"Bearer {settings.admin_webhook_token}"

        payload = {
            "request_id": message.request_id,
            "reservation_reference": message.reservation_reference,
            "subject": message.subject,
            "body": message.body,
            "recommendation": message.recommendation,
            "callback_url": f"{settings.api_base_url}/admin/callback",
            "actions": {
                "approve": message.approve_token(),
                "reject": message.reject_token(),
            },
        }

        try:
            client = self._client or httpx.Client(timeout=TIMEOUT_SECONDS)
            try:
                response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
            finally:
                if self._client is None:
                    client.close()
        except httpx.HTTPError as exc:
            logger.warning("webhook delivery of %s failed: %s", message.request_id, exc)
            return DeliveryResult.failed(f"{type(exc).__name__}: {exc}")

        return DeliveryResult.ok(f"posted to {url}")

    def poll(self) -> list[InboundReply]:
        """Nothing to poll: decisions are pushed to ``/admin/callback``."""
        return []


def build_rest_channel(settings=None, client: httpx.Client | None = None) -> RestChannel:
    settings = settings or get_settings()
    if not settings.admin_webhook_url:
        raise ChannelError("ADMIN_CHANNEL=rest requires ADMIN_WEBHOOK_URL to be set")
    return RestChannel(settings, client)
