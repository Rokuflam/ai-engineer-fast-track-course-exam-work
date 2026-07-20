"""Email channel: SMTP out, IMAP back.

The administrator gets a normal email and replies to it in a normal way. The request id is put
in the subject in square brackets and repeated in the body, because a reply can lose almost
anything else -- clients rewrite subjects, strip headers, and quote inconsistently -- but a
token that appears in both survives nearly all of it.

The reply body is handed to the admin agent to interpret. This module deliberately does not
try to work out whether "yeah that's fine, but put them on level 3" is an approval; it just
finds which request the text belongs to.
"""

from __future__ import annotations

import email
import imaplib
import logging
import re
import smtplib
from email.message import EmailMessage
from email.utils import parseaddr

from parking_bot.config import get_settings
from parking_bot.escalation.channels.base import ChannelError, DeliveryResult, InboundReply
from parking_bot.escalation.models import ChannelMessage

logger = logging.getLogger(__name__)

REQUEST_ID_RE = re.compile(r"\bAR-[A-Z2-9]{6}\b")

#: Never fetch an unbounded mailbox in one pass.
MAX_MESSAGES_PER_POLL = 50


class EmailChannel:
    """Sends approval requests by SMTP and reads replies over IMAP."""

    name = "email"

    def __init__(self, settings=None) -> None:
        self._settings = settings or get_settings()

    # --- outbound ------------------------------------------------------------------

    def send(self, message: ChannelMessage) -> DeliveryResult:
        settings = self._settings
        mail = EmailMessage()
        mail["Subject"] = f"[{message.request_id}] {message.subject}"
        mail["From"] = settings.smtp_from
        mail["To"] = settings.admin_email
        mail.set_content(self._render(message))

        try:
            with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20) as smtp:
                if settings.smtp_use_tls:
                    smtp.starttls()
                if settings.smtp_username:
                    smtp.login(settings.smtp_username, settings.smtp_password)
                smtp.send_message(mail)
        except (smtplib.SMTPException, OSError) as exc:
            # A mail server being unreachable is not a decision. Report it and let the caller
            # leave the request open so the admin panel can still resolve it.
            logger.warning("SMTP delivery of %s failed: %s", message.request_id, exc)
            return DeliveryResult.failed(f"{type(exc).__name__}: {exc}")

        return DeliveryResult.ok(f"emailed {settings.admin_email}")

    def _render(self, message: ChannelMessage) -> str:
        return (
            f"{message.body}\n\n"
            f"{'-' * 60}\n"
            "Reply to this email to decide. Either line on its own is enough:\n\n"
            f"    {message.approve_token()}\n"
            f"    {message.reject_token()}\n\n"
            "Or just reply in your own words -- the assistant will read it and will ask again "
            "if the answer is unclear. Anything you write is recorded against the decision.\n"
        )

    # --- inbound -------------------------------------------------------------------

    def poll(self) -> list[InboundReply]:
        settings = self._settings
        if not settings.imap_host:
            return []

        try:
            with imaplib.IMAP4_SSL(settings.imap_host, settings.imap_port) as imap:
                imap.login(settings.imap_username, settings.imap_password)
                imap.select(settings.imap_mailbox)
                status, data = imap.search(None, "UNSEEN")
                if status != "OK":
                    return []

                message_ids = data[0].split()[:MAX_MESSAGES_PER_POLL]
                replies: list[InboundReply] = []

                for message_id in message_ids:
                    status, payload = imap.fetch(message_id, "(RFC822)")
                    if status != "OK" or not payload or not isinstance(payload[0], tuple):
                        continue
                    reply = self._parse(payload[0][1])
                    if reply is not None:
                        replies.append(reply)
                    # Marked seen either way: an unparseable message will not parse on the
                    # next pass either, and leaving it unread would replay it forever.
                    imap.store(message_id, "+FLAGS", "\\Seen")

                return replies
        except (imaplib.IMAP4.error, OSError) as exc:
            logger.warning("IMAP poll failed: %s", exc)
            return []

    def _parse(self, raw: bytes) -> InboundReply | None:
        parsed = email.message_from_bytes(raw)
        subject = str(parsed.get("Subject", ""))
        body = _plain_text_body(parsed)

        # Subject first: it survives quoting and trimming better than the body does.
        match = REQUEST_ID_RE.search(subject) or REQUEST_ID_RE.search(body)
        if match is None:
            logger.info("ignoring reply with no request id in subject or body")
            return None

        return InboundReply(
            body=_strip_quoted(body),
            sender=parseaddr(str(parsed.get("From", "")))[1],
            request_id=match.group(0),
            metadata={"subject": subject},
        )


def _plain_text_body(message: email.message.Message) -> str:
    """Prefer text/plain; fall back to whatever single part exists."""
    if message.is_multipart():
        for part in message.walk():
            if part.get_content_type() == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace")
        return ""

    payload = message.get_payload(decode=True)
    if not payload:
        return ""
    return payload.decode(message.get_content_charset() or "utf-8", errors="replace")


def _strip_quoted(body: str) -> str:
    """Drop the quoted original, so the agent reads the reply rather than its own email.

    Without this, every reply would contain the approve/reject tokens we sent, and any parser
    -- regex or model -- would be reading our own words back.
    """
    lines: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith(">"):
            continue
        if re.match(r"^(On .+ wrote:|-{2,} ?Original Message ?-{2,}|_{5,})$", stripped):
            break
        if stripped.startswith("From:") and lines:
            break
        lines.append(line)
    return "\n".join(lines).strip()


def build_email_channel(settings=None) -> EmailChannel:
    settings = settings or get_settings()
    if not settings.smtp_host:
        raise ChannelError("ADMIN_CHANNEL=email requires SMTP_HOST to be set")
    return EmailChannel(settings)
