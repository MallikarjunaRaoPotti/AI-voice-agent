import base64
import json

from telephony.exotel_messages import (
    build_clear_message,
    build_media_message,
    decode_media_payload,
    parse_incoming_event,
)


def test_parses_connected_event():
    event = parse_incoming_event({"event": "connected"})
    assert event.event == "connected"


def test_parses_start_event_with_nested_ids():
    event = parse_incoming_event(
        {"event": "start", "start": {"streamSid": "SS123", "callSid": "CA456"}}
    )
    assert event.event == "start"
    assert event.stream_sid == "SS123"
    assert event.call_sid == "CA456"


def test_parses_start_event_with_snake_case_variant():
    event = parse_incoming_event(
        {"event": "start", "start": {"stream_sid": "SS123", "call_sid": "CA456"}}
    )
    assert event.stream_sid == "SS123"
    assert event.call_sid == "CA456"


def test_parses_top_level_stream_sid_variant():
    event = parse_incoming_event({"event": "media", "streamSid": "SS999", "media": {}})
    assert event.stream_sid == "SS999"


def test_parses_media_event_payload():
    event = parse_incoming_event({"event": "media", "media": {"payload": "aGVsbG8="}})
    assert event.media_payload_b64 == "aGVsbG8="


def test_parses_capitalized_event_and_payload_variants():
    event = parse_incoming_event({"Event": "media", "media": {"Payload": "aGVsbG8="}})
    assert event.event == "media"
    assert event.media_payload_b64 == "aGVsbG8="


def test_unknown_event_type_falls_back_gracefully():
    event = parse_incoming_event({"foo": "bar"})
    assert event.event == "unknown"
    assert event.stream_sid is None
    assert event.call_sid is None


def test_decode_media_payload_round_trip():
    raw = b"\x01\x02\x03\x04"
    event = parse_incoming_event(
        {"event": "media", "media": {"payload": base64.b64encode(raw).decode("ascii")}}
    )
    assert decode_media_payload(event) == raw


def test_decode_media_payload_handles_missing_payload():
    event = parse_incoming_event({"event": "media", "media": {}})
    assert decode_media_payload(event) == b""


def test_build_media_message_includes_required_fields():
    raw_pcm = b"\x00\x01\x02\x03"
    message = json.loads(
        build_media_message("SS1", raw_pcm, chunk_number=1, timestamp_ms=20, sequence_number=1)
    )

    assert message["event"] == "media"
    assert message["streamSid"] == "SS1"
    assert message["media"]["chunk"] == "1"
    assert message["media"]["timestamp"] == "20"
    assert message["media"]["sequenceNumber"] == "1"
    assert base64.b64decode(message["media"]["payload"]) == raw_pcm


def test_build_clear_message():
    message = json.loads(build_clear_message("SS1"))
    assert message == {"event": "clear", "streamSid": "SS1"}
