"""
Exotel AgentStream WebSocket message parsing/construction.

Verified against Exotel's own official sample bridge code
(github.com/exotel/Agent-Stream) rather than assumed:
  - Incoming event field casing is inconsistent in Exotel's own code
    (`event`/`Event`, `payload`/`Payload`, `streamSid`/`stream_sid`), so
    every lookup here checks both variants.
  - Outgoing `media` messages MUST include `chunk`, `timestamp`, and
    `sequenceNumber` - Exotel's own docs warn that omitting them causes
    some Connect streams to drop / end early.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class ExotelEvent:
    event: str  # "connected" | "start" | "media" | "stop" | "dtmf" | "mark" | "unknown"
    stream_sid: Optional[str]
    call_sid: Optional[str]
    media_payload_b64: Optional[str]
    raw: dict


def parse_incoming_event(data: dict) -> ExotelEvent:
    event = data.get("event") or data.get("Event") or "unknown"

    start = data.get("start") or data.get("Start") or {}
    stream_sid = (
        data.get("streamSid")
        or data.get("stream_sid")
        or start.get("streamSid")
        or start.get("stream_sid")
    )
    call_sid = start.get("callSid") or start.get("call_sid")

    media = data.get("media") or data.get("Media") or {}
    media_payload_b64 = media.get("payload") or media.get("Payload")

    return ExotelEvent(
        event=event,
        stream_sid=stream_sid,
        call_sid=call_sid,
        media_payload_b64=media_payload_b64,
        raw=data,
    )


def decode_media_payload(event: ExotelEvent) -> bytes:
    """Decode an incoming `media` event's base64 PCM payload."""
    if not event.media_payload_b64:
        return b""
    return base64.b64decode(event.media_payload_b64)


def build_media_message(
    stream_sid: str,
    pcm_chunk: bytes,
    chunk_number: int,
    timestamp_ms: int,
    sequence_number: int,
) -> str:
    """
    Build a JSON `media` message to send back to Exotel to play audio to
    the caller. chunk/timestamp/sequenceNumber are always included as
    strings (Exotel's own sample code sends them as strings, and its docs
    warn streams can drop early without them).
    """
    message: dict[str, Any] = {
        "event": "media",
        "streamSid": stream_sid,
        "media": {
            "payload": base64.b64encode(pcm_chunk).decode("ascii"),
            "chunk": str(chunk_number),
            "timestamp": str(timestamp_ms),
            "sequenceNumber": str(sequence_number),
        },
    }
    return json.dumps(message)


def build_clear_message(stream_sid: str) -> str:
    """
    Build a JSON `clear` message telling Exotel to discard any audio we've
    already queued for playback (used for barge-in interruption). Not
    currently triggered anywhere in Phase 2 MVP - provided for a future
    barge-in feature.
    """
    return json.dumps({"event": "clear", "streamSid": stream_sid})
