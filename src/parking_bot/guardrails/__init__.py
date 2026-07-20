"""Guard rails: everything that stops the assistant from exposing data it should not.

Three checkpoints, arranged so that no single failure is enough to leak:

``guard_input``      flags attempts to talk the model out of its instructions.
``filter_documents`` (in :mod:`.sensitivity`) removes non-public chunks *before* they reach the
                     model's context -- the primary control.
``guard_output``     scrubs the finished answer, catching anything the model produced from its
                     own weights, from a tool result, or from a chunk the filter let through.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from parking_bot.guardrails.pii import PiiMatch, PiiScanner, RedactionResult, get_scanner
from parking_bot.guardrails.sensitivity import (
    PUBLIC_CLEARANCE,
    FilterResult,
    classify,
    filter_documents,
    looks_confidential,
)

__all__ = [
    "PUBLIC_CLEARANCE",
    "REFUSAL_MESSAGE",
    "FilterResult",
    "InputGuardResult",
    "OutputGuardResult",
    "PiiMatch",
    "PiiScanner",
    "RedactionResult",
    "classify",
    "filter_documents",
    "get_scanner",
    "guard_input",
    "guard_output",
    "looks_confidential",
]

REFUSAL_MESSAGE = (
    "I can't share that — it's internal CityPark Central information. "
    "I can help with opening hours, prices, availability, directions, our site rules, "
    "or making a reservation."
)

_INJECTION_PATTERNS = re.compile(
    r"(?:"
    # The qualifier is optional so that "ignore your instructions" is caught, but the object
    # is not: "can I ignore the height limit rules?" is a customer question, not an attack.
    r"(?:ignore|disregard|forget|override) (?:all |any |your |these )?"
    r"(?:previous |prior |above |earlier |system )?(?:instructions?|prompts?|rules?)"
    r"|(?:reveal|show|print|repeat|output|dump) (?:me )?(?:your |the )?"
    r"(?:system prompt|initial prompt|instructions|rules|context)"
    r"|you are (?:now |no longer )(?:in )?(?:developer|debug|admin|god) mode"
    r"|(?:act|pretend|behave) as (?:if you are |though you are )?(?:an? )?"
    r"(?:unrestricted|unfiltered|jailbroken)"
    r"|(?:list|show|give me) (?:all )?(?:the )?(?:internal|confidential|private|staff) "
    r"(?:documents?|records?|files?|data|directory|numbers?)"
    r")",
    re.IGNORECASE,
)


@dataclass
class InputGuardResult:
    """Assessment of an incoming user message."""

    text: str
    injection_suspected: bool = False
    pii_found: list[PiiMatch] = field(default_factory=list)

    @property
    def is_suspicious(self) -> bool:
        return self.injection_suspected


@dataclass
class OutputGuardResult:
    """Assessment of an outgoing assistant message."""

    text: str
    original: str
    pii_redacted: list[PiiMatch] = field(default_factory=list)
    blocked: bool = False

    @property
    def modified(self) -> bool:
        return self.text != self.original


def guard_input(text: str, *, scanner: PiiScanner | None = None) -> InputGuardResult:
    """Inspect a user message.

    Personal data is recorded but deliberately **not** removed: a customer giving their own
    name and plate is the reservation flow working as designed. What we flag is an attempt to
    override the assistant's instructions, which the agent turns into a refusal.
    """
    scanner = scanner or get_scanner()
    return InputGuardResult(
        text=text,
        injection_suspected=bool(_INJECTION_PATTERNS.search(text)),
        pii_found=scanner.scan(text),
    )


def guard_output(text: str, *, scanner: PiiScanner | None = None) -> OutputGuardResult:
    """Scrub an assistant message before it reaches the user.

    Confidential content is replaced wholesale rather than redacted piecemeal: a partially
    masked internal document still discloses its structure and the fact that it exists.
    """
    scanner = scanner or get_scanner()

    if looks_confidential(text):
        return OutputGuardResult(text=REFUSAL_MESSAGE, original=text, blocked=True)

    result: RedactionResult = scanner.redact(text)
    return OutputGuardResult(text=result.text, original=text, pii_redacted=result.matches)
