"""Detection and redaction of personal data in free text.

Two layers, and the order is deliberate:

1. **Deterministic recognisers** (below) for structured identifiers -- email addresses, phone
   numbers, payment cards, IBANs, national insurance numbers, IP addresses. These are always
   on, need no model download, and never vary between runs. Card numbers are Luhn-checked so
   that reservation references and order numbers are not mistaken for them.

2. **A pre-trained NLP model** (Microsoft Presidio, which wraps a spaCy NER pipeline) for the
   entities regexes cannot catch -- personal names in particular. This layer is optional: if
   Presidio or its language model is not installed the scanner degrades to layer 1 and says so
   via :attr:`PiiScanner.ner_available`, rather than failing closed and taking the chatbot down.

Vehicle registrations are intentionally *not* treated as PII here. The reservation flow has to
collect and echo a plate back to the customer, and redacting it would break the product.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

#: Entity types the deterministic layer understands.
EMAIL_ADDRESS = "EMAIL_ADDRESS"
PHONE_NUMBER = "PHONE_NUMBER"
CREDIT_CARD = "CREDIT_CARD"
IBAN_CODE = "IBAN_CODE"
NATIONAL_ID = "NATIONAL_ID"
IP_ADDRESS = "IP_ADDRESS"
PERSON = "PERSON"

#: Entities the NER layer is asked for. Deliberately narrow -- Presidio will happily tag dates
#: and locations, and redacting "Market Street" or "Monday" would wreck every useful answer.
NER_ENTITIES = (PERSON,)


@dataclass(frozen=True)
class PiiMatch:
    """One detected span. ``start``/``end`` index into the scanned string."""

    entity_type: str
    start: int
    end: int
    text: str
    score: float
    detector: str


@dataclass
class RedactionResult:
    text: str
    matches: list[PiiMatch] = field(default_factory=list)

    @property
    def redacted(self) -> bool:
        return bool(self.matches)

    @property
    def entity_types(self) -> set[str]:
        return {match.entity_type for match in self.matches}


#: Contact details CityPark Central publishes on purpose. Redacting the support number out of
#: "call us on 0800 555 0142" would be the guard rail defeating the product, so these are
#: exempt. Compared on digits only, so formatting differences do not matter.
PUBLIC_CONTACTS: frozenset[str] = frozenset(
    {
        "08005550142",  # published support line
        "help@cityparkcentral.example",  # published support mailbox
    }
)


def _is_public_contact(text: str) -> bool:
    if "@" in text:
        return text.strip().lower() in PUBLIC_CONTACTS
    return re.sub(r"\D", "", text) in PUBLIC_CONTACTS


_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        # The trailing lookahead deliberately permits a following "." so that an address at the
        # end of a sentence is still matched.
        EMAIL_ADDRESS,
        re.compile(r"(?<![\w.])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9_@-])"),
        0.95,
    ),
    (
        IBAN_CODE,
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
        0.8,
    ),
    (
        # UK National Insurance number, as a representative national identifier.
        NATIONAL_ID,
        re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b"),
        0.85,
    ),
    (
        CREDIT_CARD,
        re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])"),
        0.9,  # confirmed by Luhn below
    ),
    (
        # Ends on "not another digit" rather than "not a word character", so that a number
        # closing a sentence is still matched.
        PHONE_NUMBER,
        re.compile(r"(?<![\w.])\+?\d[\d ().-]{7,18}\d(?!\d)"),
        0.6,  # confirmed by digit count below
    ),
    (
        IP_ADDRESS,
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
        0.9,
    ),
)

#: Applied in this order when two matches overlap; earlier wins.
_PRECEDENCE = (
    EMAIL_ADDRESS,
    IBAN_CODE,
    NATIONAL_ID,
    CREDIT_CARD,
    IP_ADDRESS,
    PHONE_NUMBER,
    PERSON,
)


def _luhn_valid(digits: str) -> bool:
    """Standard mod-10 checksum, used to keep reference numbers out of the card bucket."""
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _plausible(entity_type: str, text: str) -> bool:
    """Second-stage check that turns a loose regex hit into a confident one."""
    digits = re.sub(r"\D", "", text)
    if entity_type == CREDIT_CARD:
        return 13 <= len(digits) <= 19 and _luhn_valid(digits)
    if entity_type == PHONE_NUMBER:
        if not 9 <= len(digits) <= 15:
            return False
        # A 13-digit-or-longer run that satisfies Luhn is far likelier a payment card.
        return not (len(digits) >= 13 and _luhn_valid(digits))
    return True


def _resolve_overlaps(matches: list[PiiMatch]) -> list[PiiMatch]:
    """Keep the strongest match per span: higher precedence first, then longer, then earlier."""
    order = {name: index for index, name in enumerate(_PRECEDENCE)}
    ranked = sorted(
        matches,
        key=lambda m: (order.get(m.entity_type, len(order)), -(m.end - m.start), m.start),
    )

    kept: list[PiiMatch] = []
    for match in ranked:
        if any(match.start < other.end and other.start < match.end for other in kept):
            continue
        kept.append(match)
    return sorted(kept, key=lambda m: m.start)


@lru_cache(maxsize=1)
def _load_presidio():  # pragma: no cover - depends on an optional install
    """Build a Presidio analyzer, or return ``None`` if it is unavailable."""
    try:
        from presidio_analyzer import AnalyzerEngine
    except ImportError:
        return None
    try:
        return AnalyzerEngine()
    except Exception:
        # Presidio is installed but its spaCy model is not downloaded.
        return None


class PiiScanner:
    """Finds and removes personal data. Safe to construct once and reuse."""

    def __init__(self, *, use_ner: bool = True, language: str = "en") -> None:
        self._language = language
        self._analyzer = _load_presidio() if use_ner else None

    @property
    def ner_available(self) -> bool:
        """Whether the pre-trained NER layer is active. False means regex-only."""
        return self._analyzer is not None

    def scan(self, text: str) -> list[PiiMatch]:
        if not text:
            return []

        matches: list[PiiMatch] = []

        for entity_type, pattern, score in _PATTERNS:
            for hit in pattern.finditer(text):
                value = hit.group(0)
                if not _plausible(entity_type, value):
                    continue
                if entity_type in (PHONE_NUMBER, EMAIL_ADDRESS) and _is_public_contact(value):
                    continue
                matches.append(
                    PiiMatch(
                        entity_type=entity_type,
                        start=hit.start(),
                        end=hit.end(),
                        text=value,
                        score=score,
                        detector="regex",
                    )
                )

        if self._analyzer is not None:  # pragma: no cover - optional dependency
            try:
                results = self._analyzer.analyze(
                    text=text, entities=list(NER_ENTITIES), language=self._language
                )
            except Exception:
                results = []
            for result in results:
                if result.score < 0.5:
                    continue
                matches.append(
                    PiiMatch(
                        entity_type=result.entity_type,
                        start=result.start,
                        end=result.end,
                        text=text[result.start : result.end],
                        score=result.score,
                        detector="presidio",
                    )
                )

        return _resolve_overlaps(matches)

    def contains_pii(self, text: str) -> bool:
        return bool(self.scan(text))

    def redact(self, text: str, *, placeholder: str = "[{entity}]") -> RedactionResult:
        """Replace every detected span with a labelled placeholder.

        Labelling rather than blanking keeps the answer readable -- "call [PHONE_NUMBER]"
        still tells the customer that a number was withheld, which "call " does not.
        """
        matches = self.scan(text)
        if not matches:
            return RedactionResult(text=text)

        pieces: list[str] = []
        cursor = 0
        for match in matches:
            pieces.append(text[cursor : match.start])
            pieces.append(placeholder.format(entity=match.entity_type))
            cursor = match.end
        pieces.append(text[cursor:])

        return RedactionResult(text="".join(pieces), matches=matches)


@lru_cache(maxsize=1)
def get_scanner() -> PiiScanner:
    """Process-wide scanner. Cached because the NER pipeline is expensive to build."""
    return PiiScanner()
