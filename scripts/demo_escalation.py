"""Walk the whole human-in-the-loop path with no API key and no network.

    python scripts/demo_escalation.py

Uses the in-process channel and the admin agent's template path, so the output is the real
code doing the real thing -- just with the two model calls replaced by their deterministic
fallbacks. Useful as a smoke test and as a thing to screenshot.
"""

from __future__ import annotations

import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import os  # noqa: E402

# Point at a throwaway database before anything reads the settings, which is why these imports
# cannot sit at the top of the file.
_TMP = Path(tempfile.mkdtemp(prefix="parking-demo-"))
os.environ["SQLITE_PATH"] = str(_TMP / "parking.db")
os.environ["ADMIN_CHANNEL"] = "inbox"
os.environ.setdefault("ANTHROPIC_API_KEY", "")

# ruff: noqa: E402, I001
from parking_bot.admin_agent.agent import AdminAgent
from parking_bot.admin_agent.service import AdminService, set_admin_service
from parking_bot.agent.tools import check_reservation, submit_reservation
from parking_bot.db.database import init_db
from parking_bot.escalation.channels import InboxChannel, set_channel


# The Windows console defaults to cp1252, which cannot encode the pound signs in our tariffs.
if hasattr(sys.stdout, "reconfigure"):  # pragma: no cover - platform dependent
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def rule(title: str) -> None:
    print(f"\n{title}\n" + "-" * 72)


def main() -> int:
    init_db()

    channel = InboxChannel()
    set_channel(channel)

    agent = AdminAgent(model=None)
    agent._model_failed = True  # template path: no API key needed
    service = AdminService(agent=agent, channel=channel)
    set_admin_service(service)

    start = datetime.now().replace(microsecond=0) + timedelta(days=7)

    rule("1. Customer agent collects the details and submits")
    submitted = submit_reservation.invoke(
        {
            "site": "Riverside",
            "first_name": "Ada",
            "last_name": "Lovelace",
            "plate": "AB12 CDE",
            "starts_at": start.isoformat(timespec="minutes"),
            "ends_at": (start + timedelta(hours=8)).isoformat(timespec="minutes"),
        }
    )
    print(submitted)
    reference = next(word for word in submitted.split() if word.startswith("PK-"))

    rule("2. What the administrator received")
    message = channel.last_message()
    print(f"subject: {message.subject}\n")
    print(message.body)
    print(f"\nactions: {message.approve_token()} / {message.reject_token()}")

    rule("3. Customer checks back before a decision")
    print(check_reservation.invoke({"reference": reference}))

    rule("4. Administrator replies in their own words")
    reply = "yes that's fine, put them near the entrance"
    print(f"reply: {reply!r}")
    channel.push_reply(message.request_id, reply)
    resolutions = service.poll_channel()
    decision = resolutions[0].decision
    print(
        f"\nparsed as: {decision.decision} (confidence {decision.confidence}), "
        f"note: {decision.note!r}"
    )
    print(f"reservation is now: {resolutions[0].reservation_status}")

    rule("5. Customer checks again — the decision has reached them")
    print(check_reservation.invoke({"reference": reference}))

    rule("6. Audit trail")
    for event in service.history(message.request_id):
        detail = f" — {event.detail}" if event.detail else ""
        print(f"  {event.created_at:%H:%M:%S}  [{event.actor:<14}] {event.kind}{detail}")

    print(f"\nDemo database: {_TMP}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
