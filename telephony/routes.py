"""
REST API for placing outbound Malli phone calls.

HOW THE OUTBOUND CALL WORKS: POST /api/calls/outbound validates the
destination number, then asks telephony/exotel_client.py to place the
call via Exotel's Calls/connect API with our own /ws/exotel WebSocket
URL as the StreamUrl - this is the ONE step that both dials the number
AND wires the call up to our AI conversation (see telephony/ws_bridge.py
and telephony/exotel_client.py for the full explanation). No separate
Exotel dashboard configuration is required.

WHERE CREDENTIALS COME FROM: request.app.state.exotel_client, built once
at server startup (see server.py) from Config (config.py), which reads
EXOTEL_* environment variables. This module never touches them directly
and never logs them.
"""
from __future__ import annotations

import logging
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from config import Config
from telephony.errors import ExotelError, PhoneNumberError
from telephony.exotel_client import ExotelClient
from telephony.personalization import sanitize_receiver_name
from telephony.phone_validation import normalize_phone_number

logger = logging.getLogger("malli.telephony.routes")

router = APIRouter()


class OutboundCallRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    phone_number: str = Field(alias="phoneNumber", min_length=1)
    # Optional - used only to personalize Malli's greeting (see
    # telephony/personalization.py). Missing/empty falls back to the
    # plain Phase 1 greeting; sanitized before use anywhere.
    name: str = Field(default="")


class OutboundCallResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    call_sid: str = Field(alias="callSid")
    status: str
    phone_number: str = Field(alias="phoneNumber")
    name: str = ""  # the sanitized name that will actually be used, "" if none


def build_stream_url(public_base_url: str, sample_rate: int, receiver_name: str = "") -> str:
    """
    Turn our own public HTTP(S) base URL into the wss:// URL Exotel should
    open a media WebSocket to. `?sample-rate=` is required by Exotel and IS
    honored (confirmed - audio comes through at the requested rate).

    `&name=` is ALSO included here, but only as a best-effort fallback: a
    real test call showed Exotel does NOT preserve unrecognized query
    parameters when it opens the AgentStream WebSocket, so this alone is
    not reliable. The authoritative mechanism is the call_sid-keyed
    `request.app.state.pending_call_names` dict populated in
    create_outbound_call() below - see telephony/ws_bridge.py for where
    it's consumed. `receiver_name` must already be sanitized - this
    function does not sanitize again, only URL-encodes.
    """
    ws_base = public_base_url.replace("https://", "wss://").replace("http://", "ws://")
    url = f"{ws_base}/ws/exotel?sample-rate={sample_rate}"
    if receiver_name:
        url += f"&name={quote(receiver_name)}"
    return url


@router.post("/api/calls/outbound", response_model=OutboundCallResponse, response_model_by_alias=True, status_code=201)
def create_outbound_call(payload: OutboundCallRequest, request: Request) -> OutboundCallResponse:
    config: Config = request.app.state.config
    exotel: ExotelClient = request.app.state.exotel_client

    try:
        normalized_number = normalize_phone_number(payload.phone_number)
    except PhoneNumberError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_phone_number", "message": str(exc)},
        ) from exc

    sanitized_name = sanitize_receiver_name(payload.name)

    stream_url = build_stream_url(
        config.public_base_url, config.exotel_stream_sample_rate, sanitized_name
    )
    logger.info("Placing outbound call, stream_url=%s", stream_url)

    try:
        result = exotel.initiate_call(to_number=normalized_number, stream_url=stream_url)
    except ExotelError as exc:
        raise HTTPException(
            status_code=502,
            detail={"error": "exotel_api_error", "message": str(exc)},
        ) from exc

    if sanitized_name:
        # Authoritative name-passthrough: ws_bridge.py looks this up by
        # call_sid when the WebSocket's "start" event arrives (that event
        # carries the same call_sid Exotel just returned here - confirmed
        # via a real test call). Not cleaned up on a timer since a single-
        # operator trial demo's call volume makes unbounded growth a
        # non-issue in practice; ws_bridge.py pops (removes) its entry as
        # soon as it's consumed.
        request.app.state.pending_call_names[result.call_sid] = sanitized_name

    return OutboundCallResponse(
        call_sid=result.call_sid,
        status=result.status,
        phone_number=normalized_number,
        name=sanitized_name,
    )


@router.post("/api/calls/status-callback")
async def exotel_status_callback(request: Request) -> Response:
    """
    Optional webhook Exotel can call with call status updates (busy,
    no-answer, completed, etc.) if StatusCallback is configured on the
    outbound call request. NOT currently wired into initiate_call() and
    NOT independently verified against a real payload - this endpoint
    exists so the raw payload can be observed/logged on a real call before
    real parsing is added, per the project's "don't assume the API format"
    principle.
    """
    body = await request.body()
    logger.info(
        "Exotel status callback received (content-type=%s): %s",
        request.headers.get("content-type"),
        body[:2000],
    )
    return Response(status_code=200)
