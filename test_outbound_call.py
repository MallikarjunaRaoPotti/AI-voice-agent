"""
Milestone script: place ONE real outbound call via Exotel.

This uses your REAL Exotel trial credentials and REAL call minutes/credits,
and will actually ring the destination phone. It is intentionally NOT part
of `pytest tests/` (which uses only mocks, no real API calls).

Prerequisites:
  - EXOTEL_API_KEY, EXOTEL_API_TOKEN, EXOTEL_ACCOUNT_SID, EXOTEL_EXOPHONE
    set in .env (from your Exotel dashboard).
  - PUBLIC_BASE_URL set in .env to a currently-running ngrok (or similar)
    tunnel pointing at this machine's port 8000 - see README.md
    "Phase 2: Phone calls" section. The full server (`uvicorn server:app`)
    should be running so the destination phone gets connected to Malli's
    AI conversation once they answer, not just a silent/dead call.

Run with:
    python test_outbound_call.py +919876543210
"""
from __future__ import annotations

import sys

# Windows consoles often default to a non-UTF-8 codepage; force UTF-8 so
# any Telugu text in log/error output doesn't crash print().
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from config import Config, ConfigError
from telephony.errors import ExotelError, PhoneNumberError
from telephony.exotel_client import ExotelClient
from telephony.phone_validation import normalize_phone_number
from telephony.routes import build_stream_url


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <destination phone number>", file=sys.stderr)
        return 1

    try:
        config = Config.load()
        config.require_exotel_config()
    except ConfigError as exc:
        print(f"\nConfiguration error:\n{exc}\n", file=sys.stderr)
        return 1

    try:
        destination = normalize_phone_number(sys.argv[1])
    except PhoneNumberError as exc:
        print(f"\nInvalid phone number:\n{exc}\n", file=sys.stderr)
        return 1

    stream_url = build_stream_url(config.public_base_url, config.exotel_stream_sample_rate)

    print(f"About to place a REAL call to {destination}.")
    print(f"Stream URL (must be publicly reachable right now): {stream_url}")
    print("Make sure `uvicorn server:app --port 8000` is already running")
    print("in another terminal, and that your ngrok tunnel matches PUBLIC_BASE_URL.")
    confirmation = input("Type 'yes' to proceed: ").strip().lower()
    if confirmation != "yes":
        print("Cancelled.")
        return 0

    client = ExotelClient(
        account_sid=config.exotel_account_sid,
        api_key=config.exotel_api_key,
        api_token=config.exotel_api_token,
        exophone=config.exotel_exophone,
        base_url=config.exotel_base_url,
    )

    try:
        result = client.initiate_call(to_number=destination, stream_url=stream_url)
    except ExotelError as exc:
        print(f"\nCall failed:\n{exc}\n", file=sys.stderr)
        return 1

    print(f"\nCall placed. Sid={result.call_sid} status={result.status}")
    print("Watch the `uvicorn server:app` terminal for the live conversation log.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
