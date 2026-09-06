from unittest.mock import MagicMock, patch

import httpx
import pytest

from telephony.errors import ExotelError
from telephony.exotel_client import ExotelClient


def _make_client() -> ExotelClient:
    return ExotelClient(
        account_sid="sid123",
        api_key="fake-api-key",
        api_token="fake-api-token",
        exophone="+910000000000",
        base_url="https://api.in.exotel.com",
    )


def _mock_response(status_code: int, text: str) -> MagicMock:
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    response.text = text
    return response


SUCCESS_XML = """<?xml version="1.0"?>
<TwilioResponse>
  <Call>
    <Sid>call-sid-123</Sid>
    <Status>in-progress</Status>
  </Call>
</TwilioResponse>
"""


def test_initiate_call_success_parses_sid_and_status():
    client = _make_client()
    with patch("httpx.post", return_value=_mock_response(200, SUCCESS_XML)) as mock_post:
        result = client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")

    assert result.call_sid == "call-sid-123"
    assert result.status == "in-progress"


def test_url_is_built_from_the_configured_base_url_not_a_hardcoded_region():
    """
    Regression test: EXOTEL_BASE_URL is account-specific (region-pinned) -
    a request to the wrong region's URL fails with a plain 401 that looks
    identical to a bad credential. This must never fall back to a
    hardcoded subdomain silently.
    """
    client = ExotelClient(
        account_sid="sid123",
        api_key="k",
        api_token="t",
        exophone="+910000000000",
        base_url="https://api.exotel.com",
    )
    with patch("httpx.post", return_value=_mock_response(200, SUCCESS_XML)) as mock_post:
        client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")

    called_url = mock_post.call_args.args[0]
    assert called_url == "https://api.exotel.com/v1/Accounts/sid123/Calls/connect"


def test_base_url_trailing_slash_is_stripped():
    client = ExotelClient(
        account_sid="sid123",
        api_key="k",
        api_token="t",
        exophone="+910000000000",
        base_url="https://api.exotel.com/",
    )
    with patch("httpx.post", return_value=_mock_response(200, SUCCESS_XML)) as mock_post:
        client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")

    called_url = mock_post.call_args.args[0]
    assert called_url == "https://api.exotel.com/v1/Accounts/sid123/Calls/connect"


def test_initiate_call_success_missing_sid_raises_clear_error():
    client = _make_client()
    with patch("httpx.post", return_value=_mock_response(200, "<Response></Response>")):
        with pytest.raises(ExotelError, match="no call Sid"):
            client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")


def test_initiate_call_malformed_xml_raises_clear_error():
    client = _make_client()
    with patch("httpx.post", return_value=_mock_response(200, "not xml at all <<<")):
        with pytest.raises(ExotelError, match="could not be parsed"):
            client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")


@pytest.mark.parametrize("status", [401, 403])
def test_initiate_call_auth_error(status):
    client = _make_client()
    with patch("httpx.post", return_value=_mock_response(status, "<Response><Message>bad auth</Message></Response>")):
        with pytest.raises(ExotelError, match="EXOTEL_API_KEY") as exc_info:
            client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")

    assert "fake-api-key" not in str(exc_info.value)
    assert "fake-api-token" not in str(exc_info.value)


def test_initiate_call_rate_limit_error():
    client = _make_client()
    with patch("httpx.post", return_value=_mock_response(429, "<Response></Response>")):
        with pytest.raises(ExotelError, match="rate limit"):
            client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")


def test_initiate_call_server_error():
    client = _make_client()
    with patch("httpx.post", return_value=_mock_response(500, "<Response></Response>")):
        with pytest.raises(ExotelError, match="500"):
            client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")


def test_initiate_call_generic_error_includes_message_from_xml():
    client = _make_client()
    error_xml = "<Response><Message>Invalid StreamUrl</Message></Response>"
    with patch("httpx.post", return_value=_mock_response(400, error_xml)):
        with pytest.raises(ExotelError, match="Invalid StreamUrl"):
            client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")


def test_initiate_call_wraps_timeout():
    client = _make_client()
    with patch("httpx.post", side_effect=httpx.TimeoutException("timed out")):
        with pytest.raises(ExotelError, match="timed out"):
            client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")


def test_initiate_call_wraps_connect_error():
    client = _make_client()
    with patch("httpx.post", side_effect=httpx.ConnectError("no network")):
        with pytest.raises(ExotelError, match="Could not connect"):
            client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")


def test_credentials_never_appear_in_any_raised_error_message():
    client = _make_client()
    scenarios = [
        (401, "<Response><Message>bad</Message></Response>"),
        (429, "<Response></Response>"),
        (500, "<Response></Response>"),
        (400, "<Response><Message>oops</Message></Response>"),
    ]
    for status, body in scenarios:
        with patch("httpx.post", return_value=_mock_response(status, body)):
            with pytest.raises(ExotelError) as exc_info:
                client.initiate_call(to_number="+919876543210", stream_url="wss://example/ws")
        assert "fake-api-key" not in str(exc_info.value)
        assert "fake-api-token" not in str(exc_info.value)
