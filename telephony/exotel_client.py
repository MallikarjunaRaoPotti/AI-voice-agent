"""
Exotel outbound call REST client ("Connect Voice AI" API).

WHERE CREDENTIALS COME FROM: exclusively from Config (config.py), which
reads EXOTEL_API_KEY / EXOTEL_API_TOKEN / EXOTEL_ACCOUNT_SID / EXOTEL_BASE_URL
from environment variables (.env). This module never reads os.environ
directly, and never logs the api_key/api_token values.

REGIONAL BASE URL: Exotel accounts are pinned to one region's datacenter
(e.g. Mumbai = https://api.in.exotel.com, Singapore = https://api.exotel.com)
and a request to the wrong region's URL is rejected with a plain 401 -
indistinguishable from a bad credential, since region isolation happens
before credential validation. EXOTEL_BASE_URL must match the "Subdomain"
value shown on your Exotel dashboard's API Credentials page exactly - do
not assume Mumbai as a default only because most examples use it.

HOW THE OUTBOUND CALL WORKS: a single POST to Exotel's
`Calls/connect` endpoint both places the call AND bridges it to our AI -
no separate Exotel dashboard "App Bazaar"/flow configuration is needed.
Exotel dials `From` (the destination number) first; once answered, it
opens a bidirectional WebSocket to `StreamUrl` (our own server's
/ws/exotel endpoint - see telephony/ws_bridge.py) and streams the call's
audio there in real time. That WebSocket is where the actual AI
conversation (Sarvam STT -> Gemini -> Sarvam TTS, reusing Phase 1's
app/ modules unchanged) happens.

Verified against Exotel's own official sample code
(github.com/exotel/Agent-Stream/docs/CONNECT_VOICE_AI.md and
shared/place_connect_call.py), not guessed. The exact XML response body
schema was NOT independently confirmed against a live call at write time -
parsing below deliberately searches with `.//` (any descendant) rather
than assuming a specific root element, so it tolerates an unfamiliar
wrapper tag. Adjust if a real test call reveals a different shape.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from xml.etree import ElementTree

import httpx

from telephony.errors import ExotelError

logger = logging.getLogger("malli.telephony.exotel_client")


@dataclass(frozen=True)
class ExotelCallResult:
    call_sid: str
    status: str


class ExotelClient:
    def __init__(
        self,
        account_sid: str,
        api_key: str,
        api_token: str,
        exophone: str,
        base_url: str,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._account_sid = account_sid
        self._api_key = api_key
        self._api_token = api_token
        self._exophone = exophone
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds

    def initiate_call(self, to_number: str, stream_url: str) -> ExotelCallResult:
        """
        Dial `to_number` and bridge the call to `stream_url` once answered.

        IMPORTANT Exotel naming quirk: the destination number goes in the
        `From` form field (not `To`) - Exotel calls this number FIRST, then
        connects the call to our stream. `CallerId` is our ExoPhone. Do not
        swap these two.

        Raises:
            ExotelError: with a human-readable message on any failure
            (auth, rate limit, malformed response, network error). Never
            includes the API key/token in the message.
        """
        url = f"{self._base_url}/v1/Accounts/{self._account_sid}/Calls/connect"
        masked_destination = _mask_phone_number(to_number)

        try:
            response = httpx.post(
                url,
                data={
                    "From": to_number,
                    "CallerId": self._exophone,
                    "StreamUrl": stream_url,
                    "StreamType": "bidirectional",
                    "CallType": "trans",
                },
                auth=(self._api_key, self._api_token),
                timeout=self._timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise ExotelError(
                "Exotel request timed out. Check your internet connection and try again."
            ) from exc
        except httpx.ConnectError as exc:
            raise ExotelError(
                f"Could not connect to Exotel ({self._base_url}). "
                f"Check your internet connection.\nOriginal error: {exc}"
            ) from exc

        logger.info(
            "Exotel Calls/connect for %s -> status %d", masked_destination, response.status_code
        )

        if response.status_code != 200:
            raise ExotelError(self._describe_error_response(response))

        return self._parse_success_response(response.text)

    def _parse_success_response(self, xml_text: str) -> ExotelCallResult:
        try:
            root = ElementTree.fromstring(xml_text)
        except ElementTree.ParseError as exc:
            raise ExotelError(
                "Exotel returned a 200 response that could not be parsed as "
                f"XML. Raw response: {xml_text[:500]!r}"
            ) from exc

        sid_element = root.find(".//Sid")
        status_element = root.find(".//Status")

        if sid_element is None or not sid_element.text:
            raise ExotelError(
                "Exotel accepted the request but no call Sid was found in "
                f"the response. Raw response: {xml_text[:500]!r}"
            )

        return ExotelCallResult(
            call_sid=sid_element.text.strip(),
            status=(status_element.text.strip() if status_element is not None and status_element.text else "unknown"),
        )

    def _describe_error_response(self, response: httpx.Response) -> str:
        status = response.status_code
        if status in (401, 403):
            return (
                f"Exotel rejected the request as unauthorized (status {status}).\n"
                "Fix: first check that EXOTEL_BASE_URL in .env matches the exact "
                "'Subdomain' shown on your Exotel dashboard's API Credentials page "
                "- sending requests to the wrong region fails identically to a bad "
                "credential, even with fresh/regenerated keys. If that's already "
                "correct, check that EXOTEL_API_KEY, EXOTEL_API_TOKEN, and "
                "EXOTEL_ACCOUNT_SID in .env are correct and active."
            )
        if status == 429:
            return (
                "Exotel rate limit exceeded (status 429, max 200 calls/minute). "
                "Wait a moment and try again."
            )
        if status >= 500:
            return (
                f"Exotel service error (status {status}). "
                "This is likely temporary - try again shortly."
            )

        detail = self._extract_error_detail(response.text)
        return f"Exotel rejected the call request (status {status}): {detail}"

    @staticmethod
    def _extract_error_detail(xml_text: str) -> str:
        try:
            root = ElementTree.fromstring(xml_text)
        except ElementTree.ParseError:
            return xml_text[:500] if xml_text else "(no response body)"

        message_element = root.find(".//Message")
        if message_element is not None and message_element.text:
            return message_element.text.strip()
        return xml_text[:500]


def _mask_phone_number(number: str) -> str:
    """For logging only - never log a full destination number."""
    if len(number) <= 4:
        return "*" * len(number)
    return "*" * (len(number) - 4) + number[-4:]
