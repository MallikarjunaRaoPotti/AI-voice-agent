"""
The WebSocket endpoint Exotel connects to for a call's live audio -
this is where the phone call actually becomes a Malli conversation.

HOW A CALL CONNECTS TO OUR AI (end to end):
1. POST /api/calls/outbound (telephony/routes.py) tells Exotel to dial the
   destination number AND to open a bidirectional audio WebSocket to this
   exact endpoint once they answer - both in the SAME Exotel API call,
   no separate Exotel dashboard app/flow configuration needed.
2. Exotel connects here and sends JSON events: `connected` -> `start`
   (carries the call/stream IDs) -> many `media` events (base64 16-bit
   PCM audio chunks) -> `stop`.
3. Incoming audio is buffered per call by telephony/vad.py's
   UtteranceAccumulator until the caller stops talking, then
   telephony/call_session.py's CallSession.handle_utterance_streaming()
   runs the SAME Sarvam STT -> exit-phrase check -> Gemini -> Sarvam TTS
   pipeline Phase 1's main.py uses locally (app/stt.py, app/prompts.py,
   app/conversation.py, app/tts.py - reused, not rewritten), and the
   reply is streamed back out as chunked `media` events as soon as each
   sentence is ready, not after the whole reply is generated.
4. Exotel never sends a "hang up" signal to us - WE end the call
   ourselves by closing this WebSocket once the goodbye audio has been
   sent (confirmed from Exotel's own reference implementation).

RECEIVER NAME: the CallSession (and its personalized system prompt) is
built only once the "start" event arrives, not at WebSocket-accept time,
because the authoritative name lookup is keyed by the real call_sid
Exotel assigns - which we only learn from "start". A `?name=` query
param on the connection URL is also checked as a fallback, but a real
test call showed Exotel does NOT reliably preserve unrecognized query
parameters on the AgentStream WebSocket, so it cannot be trusted alone.

BARGE-IN: while Malli's reply audio is being sent, telephony/vad.py's
rms_energy() is used to peek at any media events that arrived on the
incoming queue in the meantime (the receive loop keeps draining the
socket concurrently regardless of what the send loop is doing). If loud
caller audio is detected mid-reply, sending stops immediately, a `clear`
event tells Exotel to flush whatever of Malli's audio it already buffered
(so playback actually stops on the phone, not just server-side), and the
caller's new speech is processed on the next loop iteration exactly like
any other utterance - no special re-processing needed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Literal, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.conversation import ConversationManager, GeminiLanguageModel, LlmError
from app.stt import SarvamSpeechToText, SttError
from app.tts import SarvamTextToSpeech, TtsError
from config import Config
from telephony.call_session import CallSession
from telephony.exotel_messages import (
    build_clear_message,
    build_media_message,
    decode_media_payload,
    parse_incoming_event,
)
from telephony.personalization import build_personalized_system_prompt, extract_name_from_query_params
from telephony.vad import rms_energy

logger = logging.getLogger("malli.telephony.ws_bridge")

router = APIRouter()

# Exotel/telephony frames are commonly ~20ms; matching that on the way out
# keeps playback smooth without needing to know Exotel's exact incoming cadence.
OUTGOING_FRAME_MS = 20

# Safety net: if Exotel goes silent (no event at all, not even routine
# media frames) for this long without a "stop", close proactively instead
# of waiting forever - discovered worth having after a real call left the
# connection in an ambiguous state with no further events logged.
IDLE_TIMEOUT_SECONDS = 30.0

# Real calls showed normal time-to-first-audio is ~2-4s; a real network
# hiccup once pushed a single turn to 16.8s of dead air, and the caller
# hung up before hearing anything (indistinguishable from a dropped
# call). If the first chunk of a reply takes longer than this, play
# THINKING_FILLER_TEXT once so a slow turn doesn't sound like a dead one.
FIRST_CHUNK_FILLER_TIMEOUT_SECONDS = 5.0

# Disabled after three real test calls: raising the threshold, then
# adding a grace period + sustained-check requirement (both still below,
# kept for whenever this is revisited) barely moved the needle - barge-in
# was still firing on ~75% of replies, and the caller directly confirmed
# on the call ("నీ మాట ఎందుకు సరిగ్గా రావట్లేదు?" - "why isn't your voice
# coming through properly?") that Malli's audio still wasn't getting
# through clearly. This points to continuous acoustic echo (e.g. the
# phone on speaker, picking up Malli's voice through the air for the
# whole time she's speaking) rather than a brief onset spike a threshold
# or grace period can dodge - properly fixing that needs real acoustic
# echo cancellation (correlating outgoing audio against incoming and
# subtracting it), not more threshold tuning. Until that exists, Malli
# always finishes her (short, per the personality design) reply instead
# of risking cutting herself off on her own echo.
BARGE_IN_ENABLED = False

# Deliberately set well above telephony/vad.py's UtteranceAccumulator
# threshold (300): two real test calls showed line/speakerphone echo of
# Malli's own voice was loud enough to trip 300, causing her to
# self-interrupt on nearly every reply (confirmed via repeated identical
# "Hello" transcripts, then later a caller literally reporting "signal
# problem" / "can't hear you" - both turned out to be Malli's own audio
# getting chopped off by our own barge-in, not a real network issue).
# Raising this alone to 1800 was NOT sufficient on its own (see
# BARGE_IN_GRACE_SECONDS/BARGE_IN_SUSTAIN_CHECKS below for the rest of
# the fix) - still a starting point, not exhaustively tuned.
BARGE_IN_ENERGY_THRESHOLD = 1800

# Echo of Malli's own voice is loudest in the moment right after she
# starts speaking (freshest signal on the line) - skip barge-in checks
# entirely for this long after each reply chunk starts sending, so that
# initial echo burst can never trigger a false interruption.
BARGE_IN_GRACE_SECONDS = 0.5

# Require loud incoming audio across this many consecutive ~OUTGOING_FRAME_MS
# checks (not just one) before treating it as real barge-in. A single loud
# frame is cheap for echo/line noise to produce briefly; sustained loud
# audio across multiple consecutive checks is a much stronger signal that
# a person is actually talking, not an echo spike.
BARGE_IN_SUSTAIN_CHECKS = 3

SendResult = Literal["sent", "interrupted", "disconnected"]


@router.websocket("/ws/exotel")
async def handle_exotel_stream(websocket: WebSocket) -> None:
    config: Config = websocket.app.state.config
    await websocket.accept()

    sample_rate = _sample_rate_from_query(websocket, config.exotel_stream_sample_rate)
    query_param_name = extract_name_from_query_params(websocket.query_params)
    session: Optional[CallSession] = None

    incoming: "asyncio.Queue[Optional[str]]" = asyncio.Queue()
    receiver_task = asyncio.create_task(_receive_loop(websocket, incoming))
    counters = _SequenceCounters()

    try:
        while True:
            try:
                raw = await asyncio.wait_for(incoming.get(), timeout=IDLE_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                logger.warning("No activity from Exotel for %.0fs, closing.", IDLE_TIMEOUT_SECONDS)
                break
            if raw is None:  # sentinel for "socket closed"
                logger.info("Exotel closed the WebSocket connection.")
                break

            try:
                event = parse_incoming_event(json.loads(raw))
            except json.JSONDecodeError:
                logger.warning("Received non-JSON WebSocket message, ignoring")
                continue

            if event.event == "start":
                pending_names: dict = websocket.app.state.pending_call_names
                receiver_name = pending_names.pop(event.call_sid, "") or query_param_name
                session = _build_call_session(config, sample_rate, receiver_name)
                session.call_sid, session.stream_sid = event.call_sid, event.stream_sid
                logger.info(
                    "Call started: call_sid=%s stream_sid=%s receiver_name=%r",
                    event.call_sid,
                    event.stream_sid,
                    receiver_name or None,
                )
                greeting_pcm = await asyncio.to_thread(session.greeting_pcm)
                await _send_pcm(
                    websocket,
                    session.stream_sid,
                    greeting_pcm,
                    sample_rate,
                    counters,
                    incoming if BARGE_IN_ENABLED else None,
                )
                _drain_stale_media(incoming)

            elif event.event == "media":
                if session is None:
                    continue  # media arrived before start - ignore
                frame = decode_media_payload(event)
                utterance = session.feed_media_frame(frame)
                if utterance is None:
                    continue

                interrupted = False
                should_hang_up = False
                any_chunk_sent = False
                last_reply_pcm = b""
                turn_iterator = session.handle_utterance_streaming(utterance).__aiter__()
                awaiting_first_chunk = True
                filler_sent = False
                try:
                    while True:
                        if awaiting_first_chunk and not filler_sent:
                            try:
                                turn_chunk = await asyncio.wait_for(
                                    turn_iterator.__anext__(),
                                    timeout=FIRST_CHUNK_FILLER_TIMEOUT_SECONDS,
                                )
                            except asyncio.TimeoutError:
                                filler_sent = True
                                logger.info(
                                    "Reply taking longer than %.0fs - playing a filler "
                                    "so it doesn't sound like a dropped call.",
                                    FIRST_CHUNK_FILLER_TIMEOUT_SECONDS,
                                )
                                filler_pcm = await session.thinking_filler_pcm()
                                await _send_pcm(
                                    websocket,
                                    session.stream_sid,
                                    filler_pcm,
                                    sample_rate,
                                    counters,
                                    incoming if BARGE_IN_ENABLED else None,
                                )
                                continue
                        else:
                            turn_chunk = await turn_iterator.__anext__()

                        awaiting_first_chunk = False
                        any_chunk_sent = True
                        last_reply_pcm = turn_chunk.pcm
                        should_hang_up = turn_chunk.should_hang_up
                        send_result = await _send_pcm(
                            websocket,
                            session.stream_sid,
                            turn_chunk.pcm,
                            sample_rate,
                            counters,
                            incoming if BARGE_IN_ENABLED else None,
                        )
                        if send_result == "interrupted":
                            interrupted = True
                            break
                        if send_result == "disconnected":
                            break
                except StopAsyncIteration:
                    pass
                except (SttError, LlmError, TtsError) as exc:
                    logger.error("Call turn failed, skipping this turn: %s", exc)
                    try:
                        error_pcm = await session.turn_error_pcm()
                        await _send_pcm(
                            websocket,
                            session.stream_sid,
                            error_pcm,
                            sample_rate,
                            counters,
                            incoming if BARGE_IN_ENABLED else None,
                        )
                    except Exception:
                        logger.warning("Could not play the turn-error filler either - moving on.")
                    continue

                if interrupted:
                    # Caller's new speech is already queued (that's what
                    # triggered the interruption) - just loop back around
                    # to the top and process it like any other utterance.
                    # Deliberately skip the stale-media drain below: this
                    # audio is fresh, not backlog.
                    continue

                if should_hang_up:
                    if any_chunk_sent:
                        await asyncio.sleep(_pcm_duration_seconds(last_reply_pcm, sample_rate))
                    logger.info("Ending call (exit phrase detected).")
                    break

                # A full turn (STT+LLM+TTS+playback) takes a few seconds,
                # during which _receive_loop keeps queuing whatever the
                # caller said in the meantime. Without this, that backlog
                # gets processed as the "next" utterance the moment we're
                # free, which is already stale - and if the caller kept
                # talking, the delay compounds turn over turn (confirmed
                # on a real call: replies fell further and further behind
                # the live conversation). Drop it and listen fresh instead
                # of chasing an ever-growing backlog.
                discarded = _drain_stale_media(incoming)
                if discarded:
                    logger.info(
                        "Discarded %d queued message(s) that arrived while replying "
                        "(avoids answering stale/backlogged speech).",
                        discarded,
                    )

            elif event.event in ("stop", "closed"):
                logger.info("Call ended by Exotel (event=%s)", event.event)
                break

            else:
                logger.debug("Ignoring unhandled Exotel event: %s", event.event)
    finally:
        receiver_task.cancel()
        try:
            await websocket.close()
        except Exception:
            # Best-effort cleanup only - by this point the connection may
            # already be gone (the caller hung up, Exotel disconnected
            # first, etc.), and the exact exception type for "already
            # closed" varies by ASGI server/version (confirmed on a real
            # call: uvicorn raised uvicorn.protocols.utils.ClientDisconnected,
            # which is NOT a WebSocketDisconnect/RuntimeError and slipped
            # past an earlier, narrower except clause here). Nothing
            # actionable to do differently for any failure at this point.
            pass


def _build_call_session(config: Config, sample_rate: int, receiver_name: str = "") -> CallSession:
    tts = SarvamTextToSpeech(
        api_key=config.sarvam_api_key,
        model=config.sarvam_tts_model,
        speaker=config.sarvam_tts_speaker,
        language_code=config.language_code,
    )
    stt = SarvamSpeechToText(
        api_key=config.sarvam_api_key,
        model=config.sarvam_stt_model,
        language_code=config.language_code,
    )
    llm = GeminiLanguageModel(api_key=config.gemini_api_key, model=config.gemini_model)
    # No marriage-invitation or other call-specific script - same general
    # free-chat Malli persona as Phase 1 in every respect except the
    # receiver-name data block appended when a name is available (see
    # telephony/personalization.py; SYSTEM_PROMPT itself is never edited).
    if receiver_name:
        conversation = ConversationManager(
            llm=llm, system_prompt=build_personalized_system_prompt(receiver_name)
        )
    else:
        conversation = ConversationManager(llm=llm)
    return CallSession(
        sample_rate=sample_rate,
        stt=stt,
        tts=tts,
        conversation=conversation,
        receiver_name=receiver_name,
    )


def _sample_rate_from_query(websocket: WebSocket, default_rate: int) -> int:
    raw = websocket.query_params.get("sample-rate")
    if not raw:
        return default_rate
    try:
        return int(raw)
    except ValueError:
        return default_rate


def _drain_stale_media(queue: "asyncio.Queue[Optional[str]]") -> int:
    """
    Discard already-queued `media` events (backlog audio that arrived
    while we were busy on the previous turn), so the next utterance we
    process starts fresh from "now" instead of stale/backlogged speech.
    Control events - the disconnect sentinel (None) and "stop"/"closed" -
    are preserved (put back) so the main loop doesn't miss a real
    end-of-call signal that happened to arrive during the backlog.

    Returns the number of media events discarded.
    """
    discarded = 0
    preserved: list = []
    while not queue.empty():
        raw = queue.get_nowait()
        if raw is None:
            preserved.append(raw)
            continue
        try:
            event = parse_incoming_event(json.loads(raw))
        except json.JSONDecodeError:
            preserved.append(raw)
            continue
        if event.event == "media":
            discarded += 1
        else:
            preserved.append(raw)
    for raw in preserved:
        queue.put_nowait(raw)
    return discarded


async def _receive_loop(websocket: WebSocket, queue: "asyncio.Queue[Optional[str]]") -> None:
    """
    Continuously drain the WebSocket into `queue`, independent of the main
    loop's processing speed. This matters because a single conversational
    turn can take a few seconds (STT + LLM + TTS) - without a separate
    receive loop, we'd stop reading Exotel's incoming media for that whole
    time, risking Exotel treating an unread socket as stalled/dropping it.
    """
    try:
        while True:
            message = await websocket.receive_text()
            await queue.put(message)
    except WebSocketDisconnect:
        pass
    finally:
        await queue.put(None)


class _SequenceCounters:
    def __init__(self) -> None:
        self.chunk = 0
        self.sequence = 0
        self._start_time = time.monotonic()

    def next(self) -> tuple[int, int, int]:
        self.chunk += 1
        self.sequence += 1
        timestamp_ms = int((time.monotonic() - self._start_time) * 1000)
        return self.chunk, timestamp_ms, self.sequence


async def _send_pcm(
    websocket: WebSocket,
    stream_sid: str,
    pcm_bytes: bytes,
    sample_rate: int,
    counters: "_SequenceCounters",
    incoming: "Optional[asyncio.Queue[Optional[str]]]" = None,
) -> SendResult:
    """
    Chunk PCM into ~OUTGOING_FRAME_MS frames and stream them as `media`
    events.

    If `incoming` is given, checks between frames for barge-in (the
    caller starting to talk while Malli is still speaking) by peeking at
    already-queued media events for loud audio - if detected persistently
    (see BARGE_IN_GRACE_SECONDS/BARGE_IN_SUSTAIN_CHECKS), stops sending,
    tells Exotel to flush Malli's buffered audio (`clear`), and returns
    "interrupted" so the caller can go straight to processing the
    caller's new speech instead of finishing a reply nobody is listening
    to anymore. Pass `incoming=None` to skip this check entirely.

    Returns "sent" if the full clip was sent, "disconnected" if the
    connection died partway through (logged, not raised - a dead
    connection here just means the caller already hung up, not a bug to
    surface as an error), or "interrupted" for barge-in.
    """
    if not pcm_bytes:
        return "sent"

    bytes_per_ms = (sample_rate * 2) // 1000  # 16-bit mono
    frame_size = max(2, bytes_per_ms * OUTGOING_FRAME_MS)

    send_start = time.monotonic()
    consecutive_loud_checks = 0

    for offset in range(0, len(pcm_bytes), frame_size):
        if incoming is not None and (time.monotonic() - send_start) >= BARGE_IN_GRACE_SECONDS:
            if _peek_for_barge_in(incoming, BARGE_IN_ENERGY_THRESHOLD):
                consecutive_loud_checks += 1
            else:
                consecutive_loud_checks = 0

            if consecutive_loud_checks >= BARGE_IN_SUSTAIN_CHECKS:
                logger.info("Barge-in detected - caller started speaking, stopping Malli's reply.")
                try:
                    await websocket.send_text(build_clear_message(stream_sid))
                except Exception:
                    pass  # best-effort - if the connection's already dead, nothing more to do
                return "interrupted"

        chunk = pcm_bytes[offset : offset + frame_size]
        chunk_number, timestamp_ms, sequence_number = counters.next()
        message = build_media_message(stream_sid, chunk, chunk_number, timestamp_ms, sequence_number)
        try:
            await websocket.send_text(message)
        except Exception as exc:
            # Deliberately broad: confirmed on a real call that a dead
            # connection can surface as uvicorn.protocols.utils.
            # ClientDisconnected (an OSError subclass), not just
            # WebSocketDisconnect/RuntimeError - the exact type varies by
            # ASGI server/version, and every case means the same thing
            # here (the caller is gone), so there's nothing to gain from
            # matching specific types and real risk in missing one.
            logger.warning(
                "Could not send audio - connection already closed (%s): %s",
                type(exc).__name__,
                exc,
            )
            return "disconnected"
        await asyncio.sleep(OUTGOING_FRAME_MS / 1000)
    return "sent"


def _peek_for_barge_in(queue: "asyncio.Queue[Optional[str]]", energy_threshold: int) -> bool:
    """
    Non-destructively check already-queued incoming events for loud
    caller audio (barge-in). All items are put back regardless of outcome
    - this only peeks, it never consumes what it finds (the main loop's
    normal "media" handling processes it next, whether or not this call
    triggers).
    """
    items: list = []
    triggered = False
    while not queue.empty():
        raw = queue.get_nowait()
        items.append(raw)
        if raw is None:
            continue
        try:
            event = parse_incoming_event(json.loads(raw))
        except json.JSONDecodeError:
            continue
        if event.event == "media":
            frame = decode_media_payload(event)
            if frame and rms_energy(frame) >= energy_threshold:
                triggered = True
    for raw in items:
        queue.put_nowait(raw)
    return triggered


def _pcm_duration_seconds(pcm_bytes: bytes, sample_rate: int) -> float:
    return (len(pcm_bytes) / 2) / sample_rate
