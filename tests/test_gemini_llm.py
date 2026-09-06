"""
Tests for GeminiLanguageModel - all Gemini API calls are mocked, so these
make no real network requests and cost nothing to run.
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from google.genai import types
from google.genai.errors import ClientError, ServerError

from app.conversation import GeminiLanguageModel, LlmError


async def _async_iter(text_chunks):
    for text in text_chunks:
        chunk = MagicMock()
        chunk.text = text
        yield chunk


def _consume_stream(model, messages):
    async def _collect():
        return [chunk async for chunk in model.reply_stream(messages)]

    return asyncio.run(_collect())


def _make_model_with_mock_client():
    """Return (model, mock_client) with genai.Client patched out."""
    with patch("app.conversation.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        model = GeminiLanguageModel(api_key="fake-key", model="gemini-2.5-flash")
    return model, mock_client


def test_to_gemini_contents_extracts_system_prompt_and_maps_roles():
    messages = [
        {"role": "system", "content": "SYSTEM PROMPT TEXT"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
        {"role": "user", "content": "how are you"},
    ]

    system_instruction, contents = GeminiLanguageModel._to_gemini_contents(messages)

    assert system_instruction == "SYSTEM PROMPT TEXT"
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[0].parts[0].text == "hello"
    assert contents[1].parts[0].text == "hi there"
    assert contents[2].parts[0].text == "how are you"


def test_to_gemini_contents_handles_missing_system_prompt():
    messages = [{"role": "user", "content": "hi"}]

    system_instruction, contents = GeminiLanguageModel._to_gemini_contents(messages)

    assert system_instruction is None
    assert len(contents) == 1
    assert contents[0].role == "user"


def test_reply_returns_response_text_and_calls_generate_content_with_model():
    model, mock_client = _make_model_with_mock_client()
    mock_response = MagicMock()
    mock_response.text = "  బాగున్నాను  "
    mock_client.models.generate_content.return_value = mock_response

    result = model.reply([{"role": "user", "content": "ఎలా ఉన్నారు"}])

    assert result == "బాగున్నాను"
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-flash"


def test_reply_disables_thinking_to_avoid_truncated_replies():
    """
    Regression test: gemini-3.6-flash is a "thinking" model whose internal
    reasoning tokens count against max_output_tokens. Without an explicit
    low thinking level, live testing showed short spoken replies get
    truncated to a few words (finish_reason=MAX_TOKENS) before any visible
    text is produced. This asserts the mitigation stays in place.
    """
    model, mock_client = _make_model_with_mock_client()
    mock_response = MagicMock()
    mock_response.text = "ok"
    mock_client.models.generate_content.return_value = mock_response

    model.reply([{"role": "user", "content": "hi"}])

    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    thinking_config = call_kwargs["config"].thinking_config
    assert thinking_config is not None
    assert thinking_config.thinking_level == types.ThinkingLevel.MINIMAL


def test_reply_raises_llm_error_on_empty_response():
    model, mock_client = _make_model_with_mock_client()
    mock_response = MagicMock()
    mock_response.text = "   "
    mock_client.models.generate_content.return_value = mock_response

    with pytest.raises(LlmError, match="empty response"):
        model.reply([{"role": "user", "content": "hi"}])


def test_reply_wraps_client_error_401_with_helpful_message():
    model, mock_client = _make_model_with_mock_client()
    error = ClientError(code=401, response_json={"error": {"message": "bad key"}})
    mock_client.models.generate_content.side_effect = error

    with pytest.raises(LlmError, match="GEMINI_API_KEY"):
        model.reply([{"role": "user", "content": "hi"}])


def test_reply_wraps_client_error_404_with_model_name_hint():
    model, mock_client = _make_model_with_mock_client()
    error = ClientError(code=404, response_json={"error": {"message": "not found"}})
    mock_client.models.generate_content.side_effect = error

    with pytest.raises(LlmError, match="GEMINI_MODEL"):
        model.reply([{"role": "user", "content": "hi"}])


def test_reply_wraps_server_error_5xx():
    model, mock_client = _make_model_with_mock_client()
    error = ServerError(code=503, response_json={"error": {"message": "unavailable"}})
    mock_client.models.generate_content.side_effect = error

    with pytest.raises(LlmError, match="503"):
        model.reply([{"role": "user", "content": "hi"}])


def test_reply_wraps_network_timeout():
    model, mock_client = _make_model_with_mock_client()
    mock_client.models.generate_content.side_effect = httpx.TimeoutException("timed out")

    with pytest.raises(LlmError, match="network timeout|connection error"):
        model.reply([{"role": "user", "content": "hi"}])


def test_reply_wraps_connection_error():
    model, mock_client = _make_model_with_mock_client()
    mock_client.models.generate_content.side_effect = httpx.ConnectError("no network")

    with pytest.raises(LlmError, match="network timeout|connection error"):
        model.reply([{"role": "user", "content": "hi"}])


# --- reply_stream (async streaming) -----------------------------------


def test_reply_stream_yields_chunks_as_they_arrive():
    model, mock_client = _make_model_with_mock_client()
    mock_client.aio.models.generate_content_stream = AsyncMock(
        return_value=_async_iter(["నేను", " బాగున్నాను రా"])
    )

    chunks = _consume_stream(model, [{"role": "user", "content": "ఎలా ఉన్నావ్"}])

    assert chunks == ["నేను", " బాగున్నాను రా"]


def test_reply_stream_requires_await_then_async_for_not_async_for_directly():
    """
    Regression test locking in a real mistake caught during development:
    client.aio.models.generate_content_stream(...) returns a coroutine,
    NOT an async iterator directly - 'async for chunk in stream_call'
    without awaiting first raises TypeError. Verifies the implementation
    awaits it before iterating.
    """
    model, mock_client = _make_model_with_mock_client()
    mock_client.aio.models.generate_content_stream = AsyncMock(
        return_value=_async_iter(["ok"])
    )

    chunks = _consume_stream(model, [{"role": "user", "content": "hi"}])

    assert chunks == ["ok"]
    mock_client.aio.models.generate_content_stream.assert_awaited_once()


def test_reply_stream_uses_minimal_thinking_and_correct_model():
    model, mock_client = _make_model_with_mock_client()
    mock_client.aio.models.generate_content_stream = AsyncMock(
        return_value=_async_iter(["ok"])
    )

    _consume_stream(model, [{"role": "user", "content": "hi"}])

    call_kwargs = mock_client.aio.models.generate_content_stream.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-flash"
    assert call_kwargs["config"].thinking_config.thinking_level == types.ThinkingLevel.MINIMAL


def test_reply_stream_skips_empty_chunks():
    model, mock_client = _make_model_with_mock_client()
    mock_client.aio.models.generate_content_stream = AsyncMock(
        return_value=_async_iter(["hello", "", " world"])
    )

    chunks = _consume_stream(model, [{"role": "user", "content": "hi"}])

    assert chunks == ["hello", " world"]


def test_reply_stream_raises_on_totally_empty_response():
    model, mock_client = _make_model_with_mock_client()
    mock_client.aio.models.generate_content_stream = AsyncMock(
        return_value=_async_iter(["", ""])
    )

    with pytest.raises(LlmError, match="empty response"):
        _consume_stream(model, [{"role": "user", "content": "hi"}])


def test_reply_stream_wraps_client_error():
    model, mock_client = _make_model_with_mock_client()
    error = ClientError(code=401, response_json={"error": {"message": "bad key"}})
    mock_client.aio.models.generate_content_stream = AsyncMock(side_effect=error)

    with pytest.raises(LlmError, match="GEMINI_API_KEY"):
        _consume_stream(model, [{"role": "user", "content": "hi"}])


def test_reply_stream_wraps_network_timeout():
    model, mock_client = _make_model_with_mock_client()
    mock_client.aio.models.generate_content_stream = AsyncMock(
        side_effect=httpx.TimeoutException("timed out")
    )

    with pytest.raises(LlmError, match="network timeout|connection error"):
        _consume_stream(model, [{"role": "user", "content": "hi"}])
