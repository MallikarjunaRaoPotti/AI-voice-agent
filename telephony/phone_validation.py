"""
Phone number validation/normalization for the outbound call endpoint.

Uses Google's `phonenumbers` library (a well-tested libphonenumber port)
rather than a hand-rolled regex, so real-world numbers (with/without a
country code, with spaces/dashes, etc.) are handled correctly.
"""
from __future__ import annotations

import phonenumbers

from telephony.errors import PhoneNumberError

# Default region assumed when the user doesn't include a country code
# (e.g. a bare 10-digit Indian mobile number). Malli is a Telugu voice
# agent for Indian relatives, so India is the sensible default.
DEFAULT_REGION = "IN"


def normalize_phone_number(raw: str, default_region: str = DEFAULT_REGION) -> str:
    """
    Validate and normalize a user-supplied phone number to E.164 format
    (e.g. "+919876543210").

    Raises:
        PhoneNumberError: with a human-readable message if the number is
        missing, malformed, or not a valid dialable number.
    """
    if not raw or not raw.strip():
        raise PhoneNumberError("Phone number is required.")

    try:
        parsed = phonenumbers.parse(raw.strip(), default_region)
    except phonenumbers.NumberParseException as exc:
        raise PhoneNumberError(f"'{raw}' is not a valid phone number: {exc}") from exc

    if not phonenumbers.is_valid_number(parsed):
        raise PhoneNumberError(
            f"'{raw}' is not a valid, dialable phone number. "
            "Include the country code (e.g. +91...) if it's not an Indian number."
        )

    return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
