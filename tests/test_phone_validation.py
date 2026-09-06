import pytest

from telephony.errors import PhoneNumberError
from telephony.phone_validation import normalize_phone_number


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("9876543210", "+919876543210"),
        ("+919876543210", "+919876543210"),
        ("+91 98765 43210", "+919876543210"),
        ("09876543210", "+919876543210"),
    ],
)
def test_normalizes_valid_indian_numbers(raw, expected):
    assert normalize_phone_number(raw) == expected


def test_accepts_valid_non_indian_number_with_country_code():
    # US number in E.164 - should pass through unchanged, default region
    # should not force it to be reinterpreted as Indian.
    assert normalize_phone_number("+14155552671") == "+14155552671"


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        None,
        "abc",
        "123",
        "0000000000",
    ],
)
def test_rejects_invalid_numbers(raw):
    with pytest.raises(PhoneNumberError):
        normalize_phone_number(raw)
