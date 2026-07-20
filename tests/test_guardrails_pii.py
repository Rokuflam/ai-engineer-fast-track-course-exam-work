from __future__ import annotations

import pytest

from parking_bot.guardrails.pii import (
    CREDIT_CARD,
    EMAIL_ADDRESS,
    IBAN_CODE,
    IP_ADDRESS,
    NATIONAL_ID,
    PHONE_NUMBER,
    PiiScanner,
    _luhn_valid,
)


@pytest.fixture
def scanner() -> PiiScanner:
    # NER off: these assertions are about the deterministic layer, which must hold everywhere.
    return PiiScanner(use_ner=False)


def test_email_is_detected(scanner: PiiScanner) -> None:
    matches = scanner.scan("Write to dana.whitfield@example.com about it.")

    assert [match.entity_type for match in matches] == [EMAIL_ADDRESS]


def test_international_phone_is_detected(scanner: PiiScanner) -> None:
    matches = scanner.scan("Call +44 7700 900412 for the duty manager.")

    assert PHONE_NUMBER in {match.entity_type for match in matches}


def test_valid_card_number_is_detected(scanner: PiiScanner) -> None:
    matches = scanner.scan("Card 4111 1111 1111 1111 was declined.")

    assert CREDIT_CARD in {match.entity_type for match in matches}


def test_card_like_string_failing_luhn_is_not_a_card(scanner: PiiScanner) -> None:
    """Reference and order numbers are the same shape as a card but are not one."""
    matches = scanner.scan("Order 1234 5678 9012 3456 shipped.")

    assert CREDIT_CARD not in {match.entity_type for match in matches}


def test_iban_is_detected(scanner: PiiScanner) -> None:
    matches = scanner.scan("Paid to GB29NWBK60161331926819 yesterday.")

    assert IBAN_CODE in {match.entity_type for match in matches}


def test_national_id_is_detected(scanner: PiiScanner) -> None:
    matches = scanner.scan("His NI number is AB123456C on file.")

    assert NATIONAL_ID in {match.entity_type for match in matches}


def test_entities_ending_a_sentence_are_still_caught(scanner: PiiScanner) -> None:
    """The full stop must not swallow the match -- most prose ends in one."""
    found = {match.entity_type for match in scanner.scan("Reach me at ada@example.com.")}
    assert EMAIL_ADDRESS in found

    found = {match.entity_type for match in scanner.scan("Ring +44 7700 900412.")}
    assert PHONE_NUMBER in found


def test_published_contact_details_are_not_redacted(scanner: PiiScanner) -> None:
    """Withholding the support number the company advertises would defeat the product."""
    assert scanner.scan("Call the support desk on 0800 555 0142 for help.") == []
    assert scanner.scan("Email help@cityparkcentral.example about billing.") == []


def test_a_different_number_is_still_redacted(scanner: PiiScanner) -> None:
    assert scanner.scan("Call the manager on 0800 555 9999.") != []


def test_ip_address_is_detected(scanner: PiiScanner) -> None:
    matches = scanner.scan("Terminal 10.14.22.9 reported a fault.")

    assert IP_ADDRESS in {match.entity_type for match in matches}


@pytest.mark.parametrize(
    "text",
    [
        "Your reservation is PK-4H7KQ2.",
        "The hourly rate is 3.20 and the cap is 18.00.",
        "Central Plaza opens at 06:00 and closes at 23:00.",
        "Vehicle registration AB12 CDE is on the booking.",
        "There are 143 of 620 spaces free.",
    ],
)
def test_ordinary_parking_text_is_not_flagged(scanner: PiiScanner, text: str) -> None:
    """False positives are as damaging as misses: they would mangle every useful answer."""
    assert scanner.scan(text) == []


def test_redaction_labels_rather_than_blanks(scanner: PiiScanner) -> None:
    result = scanner.redact("Email dana@example.com or call +44 7700 900412.")

    assert "[EMAIL_ADDRESS]" in result.text
    assert "[PHONE_NUMBER]" in result.text
    assert "dana@example.com" not in result.text
    assert "900412" not in result.text


def test_redaction_of_clean_text_is_a_no_op(scanner: PiiScanner) -> None:
    original = "Riverside is open 24 hours a day."
    result = scanner.redact(original)

    assert result.text == original
    assert not result.redacted


def test_overlapping_matches_resolve_to_one_entity(scanner: PiiScanner) -> None:
    """A card number also looks like a long phone number; only one may win."""
    matches = scanner.scan("4111 1111 1111 1111")

    assert len(matches) == 1
    assert matches[0].entity_type == CREDIT_CARD


def test_redaction_preserves_surrounding_text(scanner: PiiScanner) -> None:
    result = scanner.redact("Before dana@example.com after.")

    assert result.text.startswith("Before ")
    assert result.text.endswith(" after.")


def test_contains_pii_is_a_boolean_shortcut(scanner: PiiScanner) -> None:
    assert scanner.contains_pii("mail me at a@b.co")
    assert not scanner.contains_pii("mail me later")


@pytest.mark.parametrize(
    ("digits", "valid"),
    [("4111111111111111", True), ("4111111111111112", False), ("79927398713", True)],
)
def test_luhn_checksum(digits: str, valid: bool) -> None:
    assert _luhn_valid(digits) is valid


def test_scanner_reports_whether_the_ner_layer_is_active() -> None:
    """The optional dependency must be observable, not silently absent."""
    assert PiiScanner(use_ner=False).ner_available is False
