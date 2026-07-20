from __future__ import annotations

import email
from email.message import EmailMessage

import httpx
import pytest

from parking_bot.escalation.channels import (
    ChannelError,
    InboxChannel,
    build_channel,
    get_channel,
    reset_channel,
    set_channel,
)
from parking_bot.escalation.channels.email import EmailChannel, _strip_quoted
from parking_bot.escalation.channels.rest import RestChannel
from parking_bot.escalation.models import ChannelMessage


def _message(request_id: str = "AR-ABC234") -> ChannelMessage:
    return ChannelMessage(
        request_id=request_id,
        reservation_reference="PK-XYZ789",
        subject="Parking reservation needs a decision",
        body="Recommend approving. Riverside, 8 hours.",
        recommendation="approve",
    )


# --- registry ----------------------------------------------------------------------


def test_default_channel_is_the_inbox() -> None:
    assert build_channel().name == "inbox"


def test_unknown_channel_is_rejected() -> None:
    with pytest.raises(ChannelError, match="unknown ADMIN_CHANNEL"):
        build_channel("carrier-pigeon")


def test_get_channel_is_cached_and_resettable() -> None:
    first = get_channel()
    assert get_channel() is first

    reset_channel()
    assert get_channel() is not first


def test_set_channel_installs_an_explicit_instance() -> None:
    channel = InboxChannel()
    set_channel(channel)

    assert get_channel() is channel


def test_email_channel_requires_a_host(monkeypatch: pytest.MonkeyPatch) -> None:
    from parking_bot.config import get_settings

    monkeypatch.setenv("SMTP_HOST", "")
    get_settings.cache_clear()

    with pytest.raises(ChannelError, match="SMTP_HOST"):
        build_channel("email")


def test_rest_channel_requires_a_url() -> None:
    with pytest.raises(ChannelError, match="ADMIN_WEBHOOK_URL"):
        build_channel("rest")


# --- inbox -------------------------------------------------------------------------


def test_inbox_records_what_was_sent() -> None:
    channel = InboxChannel()

    result = channel.send(_message())

    assert result.delivered
    assert channel.last_message().request_id == "AR-ABC234"


def test_inbox_poll_drains_pushed_replies() -> None:
    channel = InboxChannel()
    channel.push_reply("AR-ABC234", "yes fine")

    first = channel.poll()
    second = channel.poll()

    assert [reply.request_id for reply in first] == ["AR-ABC234"]
    assert second == []  # drained, not replayed


# --- email -------------------------------------------------------------------------


def test_email_body_carries_both_action_tokens() -> None:
    rendered = EmailChannel()._render(_message())

    assert "APPROVE AR-ABC234" in rendered
    assert "REJECT AR-ABC234" in rendered


def test_smtp_failure_is_reported_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreachable mail server must not lose the booking."""

    def explode(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr("smtplib.SMTP", explode)

    result = EmailChannel().send(_message())

    assert not result.delivered
    assert "connection refused" in result.detail


def _raw(subject: str, body: str, sender: str = "dana@example.com") -> bytes:
    mail = EmailMessage()
    mail["Subject"] = subject
    mail["From"] = sender
    mail["To"] = "assistant@example.com"
    mail.set_content(body)
    return mail.as_bytes()


def test_reply_is_matched_by_the_subject_line() -> None:
    reply = EmailChannel()._parse(_raw("Re: [AR-ABC234] decision", "Yes, that's fine."))

    assert reply.request_id == "AR-ABC234"
    assert reply.sender == "dana@example.com"
    assert "that's fine" in reply.body


def test_reply_is_matched_by_the_body_when_the_subject_was_rewritten() -> None:
    """Some clients mangle subjects; the token in the body is the backstop."""
    reply = EmailChannel()._parse(_raw("Fwd: parking", "APPROVE AR-ABC234"))

    assert reply.request_id == "AR-ABC234"


def test_reply_with_no_request_id_is_ignored() -> None:
    assert EmailChannel()._parse(_raw("Out of office", "I am away")) is None


def test_quoted_original_is_stripped() -> None:
    """Without this, every reply would contain the tokens we sent ourselves."""
    body = (
        "Yes, approve it.\n"
        "\n"
        "On Tue 14 Aug 2026 at 09:00, assistant wrote:\n"
        "> APPROVE AR-ABC234\n"
        "> REJECT AR-ABC234\n"
    )

    stripped = _strip_quoted(body)

    assert stripped == "Yes, approve it."
    assert "REJECT" not in stripped


def test_multipart_reply_prefers_the_plain_text_part() -> None:
    mail = EmailMessage()
    mail["Subject"] = "[AR-ABC234] re"
    mail["From"] = "d@example.com"
    mail.set_content("plain approval")
    mail.add_alternative("<p>html approval</p>", subtype="html")

    reply = EmailChannel()._parse(mail.as_bytes())

    assert "plain approval" in reply.body
    assert "<p>" not in reply.body


def test_email_poll_without_imap_configured_returns_nothing() -> None:
    assert EmailChannel().poll() == []


def test_plain_text_body_of_an_empty_message_is_empty() -> None:
    from parking_bot.escalation.channels.email import _plain_text_body

    assert _plain_text_body(email.message_from_string("Subject: x\n\n")) == ""


# --- rest --------------------------------------------------------------------------


def _rest_channel(handler, monkeypatch: pytest.MonkeyPatch) -> RestChannel:
    from parking_bot.config import get_settings

    monkeypatch.setenv("ADMIN_WEBHOOK_URL", "https://ops.example/parking")
    monkeypatch.setenv("ADMIN_WEBHOOK_TOKEN", "s3cret")
    get_settings.cache_clear()

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return RestChannel(get_settings(), client)


def test_rest_posts_the_request_and_a_callback_url(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = __import__("json").loads(request.content)
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(202)

    result = _rest_channel(handler, monkeypatch).send(_message())

    assert result.delivered
    assert captured["auth"] == "Bearer s3cret"
    assert captured["json"]["request_id"] == "AR-ABC234"
    assert captured["json"]["callback_url"].endswith("/admin/callback")
    assert captured["json"]["actions"]["approve"] == "APPROVE AR-ABC234"


def test_rest_reports_a_failing_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    result = _rest_channel(handler, monkeypatch).send(_message())

    assert not result.delivered
    assert "HTTPStatusError" in result.detail


def test_rest_without_a_url_fails_cleanly() -> None:
    assert RestChannel().send(_message()).delivered is False


def test_rest_poll_is_empty_because_decisions_are_pushed() -> None:
    assert RestChannel().poll() == []
