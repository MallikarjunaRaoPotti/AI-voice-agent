"""Exception types for the Phase 2 telephony layer, human-readable messages only."""
from __future__ import annotations


class ExotelError(Exception):
    """Raised when a call to the Exotel REST API fails."""


class PhoneNumberError(Exception):
    """Raised when a user-supplied phone number fails validation."""
