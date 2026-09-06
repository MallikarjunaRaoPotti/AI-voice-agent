import asyncio
import base64
import json
from typing import Optional

import numpy as np
from fastapi import WebSocketDisconnect

import telephony.ws_bridge as ws_bridge
from telephony.ws_bridge import (
    _SequenceCounters,
    _drain_stale_media,
    _pcm_duration_seconds,
    _send_pcm,
)


def np_int16_bytes(amplitude: int, n_samples: int) -> bytes:
    if amplitude == 0:
        samples = np.zeros(n_samples, dtype=np.int16)
    else:
        samples = np.full(n_samples, amplitude, dtype=np.int16)
    return samples.tobytes()


class FakeWebSocket:
    def __init__(self, fail_after: Optional[int] = None, fail_with: type = WebSocketDisconnect):
        self.sent_messages: list[str] = []
        self._fail_after = fail_after
        self._fail_with = fail_with

    async def send_text(self, message: str) -> None:
        if self._fail_after is not None and len(self.sent_messages) >= self._fail_after:
            raise self._fail_with()
        self.sent_messages.append(message)


def test_send_pcm_sends_all_frames_and_returns_sent():
    ws = FakeWebSocket()
    counters = _SequenceCounters()
    pcm = b"\x00\x01" * 1000  # a few frames worth at 8kHz/20ms framing

    result = asyncio.run(_send_pcm(ws, "SS1", pcm, sample_rate=8000, counters=counters))

    assert result == "sent"
    assert len(ws.sent_messages) > 0


def test_send_pcm_returns_disconnected_and_does_not_raise_when_connection_dies_midway():
    """
    Regression test for a real issue observed on a live call: if the
    connection is already closed partway through streaming a reply (e.g.
    the caller hung up), send_pcm must stop cleanly instead of raising
    (which would otherwise propagate and could leave the handler stuck).
    """
    ws = FakeWebSocket(fail_after=1)
    counters = _SequenceCounters()
    pcm = b"\x00\x01" * 5000  # enough bytes for multiple frames

    result = asyncio.run(_send_pcm(ws, "SS1", pcm, sample_rate=8000, counters=counters))

    assert result == "disconnected"
    assert len(ws.sent_messages) == 1  # sent what it could before the failure


def test_send_pcm_handles_uvicorn_client_disconnected_not_just_starlette_types():
    """
    Regression test for a real bug found on a live call: uvicorn's
    websockets implementation raised uvicorn.protocols.utils.
    ClientDisconnected (an OSError subclass, unrelated to
    WebSocketDisconnect/RuntimeError) when trying to send the goodbye
    audio after the caller had already hung up. An earlier, narrower
    except clause let this propagate and crash the request handler
    instead of ending the call cleanly.
    """
    from uvicorn.protocols.utils import ClientDisconnected

    ws = FakeWebSocket(fail_after=0, fail_with=ClientDisconnected)
    counters = _SequenceCounters()
    pcm = b"\x00\x01" * 1000

    result = asyncio.run(_send_pcm(ws, "SS1", pcm, sample_rate=8000, counters=counters))

    assert result == "disconnected"
    assert ws.sent_messages == []


def test_send_pcm_empty_bytes_is_a_noop_and_returns_sent():
    ws = FakeWebSocket()
    counters = _SequenceCounters()

    result = asyncio.run(_send_pcm(ws, "SS1", b"", sample_rate=8000, counters=counters))

    assert result == "sent"
    assert ws.sent_messages == []


def test_send_pcm_without_incoming_queue_skips_barge_in_check():
    """incoming=None (the default) means no barge-in checking at all - existing callers unaffected."""
    ws = FakeWebSocket()
    counters = _SequenceCounters()
    pcm = b"\x00\x01" * 1000

    result = asyncio.run(_send_pcm(ws, "SS1", pcm, sample_rate=8000, counters=counters, incoming=None))

    assert result == "sent"


def test_send_pcm_detects_barge_in_and_sends_clear_message(monkeypatch):
    """
    Regression test for the requested interruption/barge-in behavior:
    if loud caller audio is persistently sitting in the incoming queue
    while Malli is sending her reply, sending must eventually stop and a
    `clear` event must be sent so Exotel flushes buffered audio too.
    Grace period and sustain-checks are reduced to 0/1 here to test the
    underlying queue-peeking mechanics in isolation from the production
    timing tuning, which has its own dedicated tests below.
    """
    monkeypatch.setattr(ws_bridge, "BARGE_IN_GRACE_SECONDS", 0.0)
    monkeypatch.setattr(ws_bridge, "BARGE_IN_SUSTAIN_CHECKS", 1)
    loud_frame = np_int16_bytes(amplitude=5000, n_samples=200)
    queue = _make_queue(_media_message(base64.b64encode(loud_frame).decode("ascii")))
    ws = FakeWebSocket()
    counters = _SequenceCounters()
    pcm = b"\x00\x01" * 5000  # several frames worth, so interruption has room to happen

    result = asyncio.run(
        _send_pcm(ws, "SS1", pcm, sample_rate=8000, counters=counters, incoming=queue)
    )

    assert result == "interrupted"
    assert len(ws.sent_messages) == 1  # only the clear message, no media frames
    sent = json.loads(ws.sent_messages[0])
    assert sent == {"event": "clear", "streamSid": "SS1"}
    # The triggering event must be preserved (not consumed) so the main
    # loop processes it normally as the caller's new utterance.
    assert queue.qsize() == 1


def test_send_pcm_quiet_incoming_audio_does_not_trigger_barge_in(monkeypatch):
    monkeypatch.setattr(ws_bridge, "BARGE_IN_GRACE_SECONDS", 0.0)
    monkeypatch.setattr(ws_bridge, "BARGE_IN_SUSTAIN_CHECKS", 1)
    quiet_frame = np_int16_bytes(amplitude=0, n_samples=200)
    queue = _make_queue(_media_message(base64.b64encode(quiet_frame).decode("ascii")))
    ws = FakeWebSocket()
    counters = _SequenceCounters()
    pcm = b"\x00\x01" * 1000

    result = asyncio.run(
        _send_pcm(ws, "SS1", pcm, sample_rate=8000, counters=counters, incoming=queue)
    )

    assert result == "sent"


def test_send_pcm_skips_barge_in_checks_during_grace_period(monkeypatch):
    """
    Regression test for a real bug found on two live calls: echo of
    Malli's own voice re-entering the line was loudest right as she
    started speaking, immediately self-interrupting her on nearly every
    reply (which sounded to the human caller like a broken/unclear
    connection). Even a persistently "loud" signal must be ignored for
    the grace window right after a reply starts sending.
    """
    monkeypatch.setattr(ws_bridge, "BARGE_IN_GRACE_SECONDS", 1000.0)
    monkeypatch.setattr(ws_bridge, "BARGE_IN_SUSTAIN_CHECKS", 1)
    monkeypatch.setattr(ws_bridge, "_peek_for_barge_in", lambda queue, threshold: True)

    ws = FakeWebSocket()
    counters = _SequenceCounters()
    pcm = b"\x00\x01" * 1000

    result = asyncio.run(
        _send_pcm(ws, "SS1", pcm, sample_rate=8000, counters=counters, incoming=asyncio.Queue())
    )

    assert result == "sent"


def test_send_pcm_requires_sustained_loud_checks_before_interrupting(monkeypatch):
    """A single loud reading (e.g. a brief echo spike) must not interrupt Malli by itself."""
    monkeypatch.setattr(ws_bridge, "BARGE_IN_GRACE_SECONDS", 0.0)
    monkeypatch.setattr(ws_bridge, "BARGE_IN_SUSTAIN_CHECKS", 3)
    responses = iter([True, False] * 10)
    monkeypatch.setattr(ws_bridge, "_peek_for_barge_in", lambda queue, threshold: next(responses, False))

    ws = FakeWebSocket()
    counters = _SequenceCounters()
    pcm = b"\x00\x01" * 1000

    result = asyncio.run(
        _send_pcm(ws, "SS1", pcm, sample_rate=8000, counters=counters, incoming=asyncio.Queue())
    )

    assert result == "sent"


def test_send_pcm_interrupts_once_sustain_threshold_is_reached(monkeypatch):
    monkeypatch.setattr(ws_bridge, "BARGE_IN_GRACE_SECONDS", 0.0)
    monkeypatch.setattr(ws_bridge, "BARGE_IN_SUSTAIN_CHECKS", 2)
    call_count = {"n": 0}

    def fake_peek(queue, threshold):
        call_count["n"] += 1
        return True

    monkeypatch.setattr(ws_bridge, "_peek_for_barge_in", fake_peek)

    ws = FakeWebSocket()
    counters = _SequenceCounters()
    pcm = b"\x00\x01" * 5000

    result = asyncio.run(
        _send_pcm(ws, "SS1", pcm, sample_rate=8000, counters=counters, incoming=asyncio.Queue())
    )

    assert result == "interrupted"
    assert call_count["n"] == 2  # triggered exactly at the sustain threshold, not before


def test_sequence_counters_increment_monotonically():
    counters = _SequenceCounters()
    c1, t1, s1 = counters.next()
    c2, t2, s2 = counters.next()

    assert (c1, s1) == (1, 1)
    assert (c2, s2) == (2, 2)
    assert t2 >= t1


def test_pcm_duration_seconds():
    # 8000 Hz, 16-bit mono: 1 second = 8000 * 2 bytes
    assert _pcm_duration_seconds(b"\x00" * 16000, sample_rate=8000) == 1.0


def _media_message(payload: str = "aGVsbG8=") -> str:
    return json.dumps({"event": "media", "media": {"payload": payload}})


def _make_queue(*items) -> "asyncio.Queue":
    queue: asyncio.Queue = asyncio.Queue()
    for item in items:
        queue.put_nowait(item)
    return queue


def test_drain_stale_media_discards_only_media_events():
    """
    Regression test for a real issue observed on a live call: replies
    fell progressively further behind the conversation because backlog
    audio that arrived during a multi-second turn (STT+LLM+TTS) got
    processed as the "next" utterance instead of being dropped. This
    verifies media events are discarded but control events are not.
    """
    queue = _make_queue(_media_message(), _media_message(), _media_message())

    discarded = _drain_stale_media(queue)

    assert discarded == 3
    assert queue.empty()


def test_drain_stale_media_preserves_stop_event():
    stop_message = json.dumps({"event": "stop"})
    queue = _make_queue(_media_message(), stop_message, _media_message())

    discarded = _drain_stale_media(queue)

    assert discarded == 2
    assert queue.qsize() == 1
    remaining = queue.get_nowait()
    assert remaining == stop_message


def test_drain_stale_media_preserves_disconnect_sentinel():
    queue = _make_queue(_media_message(), None, _media_message())

    discarded = _drain_stale_media(queue)

    assert discarded == 2
    assert queue.qsize() == 1
    assert queue.get_nowait() is None


def test_drain_stale_media_preserves_unparseable_messages():
    queue = _make_queue(_media_message(), "not valid json")

    discarded = _drain_stale_media(queue)

    assert discarded == 1
    assert queue.qsize() == 1
    assert queue.get_nowait() == "not valid json"


def test_drain_stale_media_on_empty_queue_returns_zero():
    queue: asyncio.Queue = asyncio.Queue()
    assert _drain_stale_media(queue) == 0


def test_barge_in_is_disabled_by_default():
    """
    Locks in a deliberate rollback: three real test calls showed
    threshold/grace/sustain tuning couldn't distinguish continuous
    acoustic echo (phone on speaker) from genuine caller speech, and the
    caller confirmed on-call that Malli's audio still wasn't getting
    through clearly. Barge-in stays off (handle_exotel_stream passes
    incoming=None to _send_pcm regardless of BARGE_IN_ENABLED's value)
    until real echo cancellation exists - not an accidental regression if
    this flag ever flips back.
    """
    assert ws_bridge.BARGE_IN_ENABLED is False
