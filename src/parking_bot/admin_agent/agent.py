"""The second agent: the one that talks to the administrator.

Two jobs, both of them things a language model is genuinely better at than code:

* **Drafting the briefing** -- turning a reservation and a list of findings into something a
  busy duty manager can act on in ten seconds.
* **Reading the reply** -- deciding whether "yeah go on then, but stick them on level 3" is an
  approval.

Everything else is deliberately not the model's job. The checks are arithmetic
(:mod:`parking_bot.admin_agent.risk`), and an explicit ``APPROVE AR-XXXXXX`` token is matched
by a regex before the model is ever consulted, because that answer is unambiguous and should
not cost a round trip or carry any chance of being misread.

Both LLM paths degrade to a deterministic fallback if the model is unavailable or errors.
Losing the API key should mean plainer briefings, not a system that cannot escalate.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from parking_bot.admin_agent.prompts import (
    BRIEFING_HUMAN,
    BRIEFING_SYSTEM,
    DECISION_HUMAN,
    DECISION_SYSTEM,
)
from parking_bot.db.models import ParkingLot, Reservation
from parking_bot.escalation.models import AdminDecision, RiskAssessment

logger = logging.getLogger(__name__)

#: Unambiguous instructions. Matched before the model is consulted.
_APPROVE_TOKEN = re.compile(r"\bAPPROVE\b(?:\s+AR-[A-Z2-9]{6})?", re.IGNORECASE)
_REJECT_TOKEN = re.compile(r"\b(?:REJECT|REFUSE|DECLINE)\b(?:\s+AR-[A-Z2-9]{6})?", re.IGNORECASE)

#: Below this, the agent refuses to act on its own reading and asks the human again.
MIN_DECISION_CONFIDENCE = 0.6


@dataclass
class BriefingContext:
    """Everything the briefing chain is allowed to know."""

    reservation: Reservation
    lot: ParkingLot
    assessment: RiskAssessment
    overlapping: int

    def as_prompt_values(self) -> dict[str, str]:
        duration = self.reservation.ends_at - self.reservation.starts_at
        hours = duration.total_seconds() / 3600
        readable = f"{duration.days} days" if duration.days else f"{hours:.0f} hours"

        return {
            "recommendation": self.assessment.recommendation,
            "reference": self.reservation.reference,
            "customer": f"{self.reservation.first_name} {self.reservation.last_name}",
            "plate": self.reservation.plate,
            "site": self.lot.name,
            "total_spaces": str(self.lot.total_spaces),
            "covered": "covered garage" if self.lot.is_covered else "open surface lot",
            "starts": f"{self.reservation.starts_at:%a %d %b %Y, %H:%M}",
            "ends": f"{self.reservation.ends_at:%a %d %b %Y, %H:%M}",
            "duration": readable,
            "created": f"{self.reservation.created_at:%Y-%m-%d %H:%M} UTC",
            "findings": self.assessment.describe(),
            "overlapping": str(self.overlapping),
        }


class AdminAgent:
    """Drafts approval briefings and interprets the administrator's replies."""

    def __init__(self, model=None) -> None:
        self._model = model
        self._model_failed = False

    # --- model access ---------------------------------------------------------------

    @property
    def model(self):
        """The chat model, or ``None`` if it cannot be built.

        Cached negatively as well as positively: once we know there is no usable model, every
        subsequent call takes the fallback path immediately instead of re-raising.
        """
        if self._model is None and not self._model_failed:
            try:
                from parking_bot.agent.llm import get_chat_model

                self._model = get_chat_model()
            except Exception as exc:
                logger.info("admin agent running without a model: %s", exc)
                self._model_failed = True
        return self._model

    @property
    def uses_model(self) -> bool:
        return self.model is not None

    # --- briefing -------------------------------------------------------------------

    def draft_briefing(self, context: BriefingContext) -> str:
        """Compose the message the administrator will read."""
        model = self.model
        if model is None:
            return self._fallback_briefing(context)

        chain = (
            ChatPromptTemplate.from_messages(
                [("system", BRIEFING_SYSTEM), ("human", BRIEFING_HUMAN)]
            )
            | model
            | StrOutputParser()
        )

        try:
            drafted = chain.invoke(context.as_prompt_values()).strip()
        except Exception as exc:
            logger.warning("briefing generation failed, using the template: %s", exc)
            return self._fallback_briefing(context)

        # An empty or truncated draft is worse than the template, which always carries the
        # facts the administrator needs.
        return drafted if len(drafted) > 40 else self._fallback_briefing(context)

    def _fallback_briefing(self, context: BriefingContext) -> str:
        """Deterministic briefing. Plainer than the model's, and never wrong."""
        values = context.as_prompt_values()
        verdict = {
            "approve": "No issues found — recommend approving.",
            "review": "Needs a look before approving.",
            "reject": "Recommend rejecting.",
        }[context.assessment.recommendation]

        return (
            f"{verdict}\n\n"
            f"Reservation {values['reference']}\n"
            f"- Customer: {values['customer']}\n"
            f"- Vehicle: {values['plate']}\n"
            f"- Site: {values['site']}\n"
            f"- Period: {values['starts']} to {values['ends']} ({values['duration']})\n\n"
            f"Findings:\n{values['findings']}\n\n"
            f"Capacity: {values['overlapping']} of {values['total_spaces']} spaces already "
            "committed for this period."
        )

    # --- reply interpretation --------------------------------------------------------

    def interpret_reply(
        self, reply: str, *, reference: str = "", site: str = ""
    ) -> AdminDecision:
        """Turn an administrator's reply into a structured decision.

        Explicit tokens are matched first: they are unambiguous, so spending a model call and
        accepting any misread probability on them would be a poor trade.
        """
        text = (reply or "").strip()
        if not text:
            return AdminDecision(decision="unclear", note="Empty reply.", confidence=1.0)

        token = self._match_token(text)
        if token is not None:
            return token

        model = self.model
        if model is None:
            return self._fallback_interpretation(text)

        chain = ChatPromptTemplate.from_messages(
            [("system", DECISION_SYSTEM), ("human", DECISION_HUMAN)]
        ) | model.with_structured_output(AdminDecision)

        try:
            decision = chain.invoke({"reply": text, "reference": reference, "site": site})
        except Exception as exc:
            logger.warning("decision parsing failed, falling back to keywords: %s", exc)
            return self._fallback_interpretation(text)

        if not isinstance(decision, AdminDecision):  # pragma: no cover - defensive
            return self._fallback_interpretation(text)

        # A low-confidence reading is treated as no reading at all. Asking the manager again
        # costs a message; confirming a booking they refused costs a bay and their trust.
        if decision.is_actionable and decision.confidence < MIN_DECISION_CONFIDENCE:
            return AdminDecision(
                decision="unclear",
                note=f"Reply was ambiguous: {decision.note or text[:120]}",
                confidence=decision.confidence,
            )
        return decision

    def _match_token(self, text: str) -> AdminDecision | None:
        """Match an explicit APPROVE/REJECT instruction, if one is present and unopposed."""
        approve = bool(_APPROVE_TOKEN.search(text))
        reject = bool(_REJECT_TOKEN.search(text))

        if approve and reject:
            return None  # both present: let the model read the sentence
        if approve:
            return AdminDecision(
                decision="approved", note=_strip_token(text), confidence=1.0
            )
        if reject:
            return AdminDecision(
                decision="rejected", note=_strip_token(text), confidence=1.0
            )
        return None

    def _fallback_interpretation(self, text: str) -> AdminDecision:
        """Keyword reading, used only when no model is available.

        Intentionally timid: it recognises a handful of unmistakable phrasings and answers
        "unclear" for everything else, because a wrong guess here changes a booking.
        """
        lowered = f" {text.lower()} "

        positive = (" yes ", " ok ", " okay ", " fine ", " agreed ", " go ahead ", " confirm ")
        negative = (" no ", " nope ", " deny ", " denied ", " refuse ", " not this ", " cancel ")

        hits_positive = any(word in lowered for word in positive)
        hits_negative = any(word in lowered for word in negative)

        if hits_positive and not hits_negative:
            return AdminDecision(decision="approved", note=text, confidence=0.7)
        if hits_negative and not hits_positive:
            return AdminDecision(decision="rejected", note=text, confidence=0.7)

        return AdminDecision(
            decision="unclear",
            note="Could not read the reply without a model available.",
            confidence=0.0,
        )


def _strip_token(text: str) -> str:
    """Keep whatever the administrator wrote around the instruction word."""
    cleaned = _APPROVE_TOKEN.sub("", text)
    cleaned = _REJECT_TOKEN.sub("", cleaned)
    return " ".join(cleaned.split()).strip(" .,-;:")


_default_agent: AdminAgent | None = None


def get_admin_agent() -> AdminAgent:
    global _default_agent
    if _default_agent is None:
        _default_agent = AdminAgent()
    return _default_agent


def reset_admin_agent() -> None:
    global _default_agent
    _default_agent = None


def format_customer_notification(
    reservation: Reservation, decision: AdminDecision, *, decided_at: datetime | None = None
) -> str:
    """The message the customer sees once a decision is made."""
    when = f"{(decided_at or datetime.now()):%Y-%m-%d %H:%M}"
    if decision.decision == "approved":
        head = f"Reservation {reservation.reference} has been confirmed."
    else:
        head = f"Reservation {reservation.reference} was not approved."
    note = f" Note from the parking team: {decision.note}" if decision.note else ""
    return f"{head}{note} (Decided {when}.)"
