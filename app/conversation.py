"""
Conversation history + LLM (Google Gemini) response generation.

Kept independent of STT/TTS/audio so Phase 2 can reuse the exact same
conversation logic when the audio layer is replaced by a telephony stream.
"""
from __future__ import annotations

import logging
from typing import AsyncIterator, List, Protocol, TypedDict

import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError

from app.prompts import SYSTEM_PROMPT

logger = logging.getLogger("malli.conversation")


class LlmError(Exception):
    """Raised when generating a reply fails, with a human-readable message."""


class Message(TypedDict):
    role: str
    content: str


class LanguageModel(Protocol):
    def reply(self, messages: List[Message]) -> str:
        """Return an assistant reply for the given message history."""
        ...

    def reply_stream(self, messages: List[Message]) -> AsyncIterator[str]:
        """
        Yield reply text chunks as the model generates them, for
        low-latency streaming (see GeminiLanguageModel.reply_stream).
        Optional in practice - only the Phase 2 phone-call path uses this;
        Phase 1's main.py only ever calls reply().
        """
        ...


# Gemini has no "system" role in its content list - the system prompt is
# passed separately via GenerateContentConfig.system_instruction, and the
# remaining turns use "user" / "model" (not "assistant").
_GEMINI_ROLE_MAP = {"user": "user", "assistant": "model"}


class GeminiLanguageModel:
    def __init__(self, api_key: str, model: str, timeout_seconds: float = 30.0) -> None:
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
        )
        self._model = model

    def reply(self, messages: List[Message]) -> str:
        system_instruction, contents = self._to_gemini_contents(messages)

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.7,
                    max_output_tokens=200,
                    # Gemini's "thinking" tokens are billed against
                    # max_output_tokens and can otherwise consume the whole
                    # budget before any visible reply text is produced,
                    # truncating short spoken replies. This is a voice
                    # agent, not a reasoning task, so keep thinking minimal.
                    thinking_config=types.ThinkingConfig(
                        thinking_level=types.ThinkingLevel.MINIMAL
                    ),
                ),
            )
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            raise LlmError(
                "Could not reach Gemini (network timeout or connection error). "
                "Check your internet connection and try again.\n"
                f"Original error: {exc}"
            ) from exc
        except APIError as exc:
            raise LlmError(self._describe_api_error(exc)) from exc
        except Exception as exc:
            raise LlmError(
                f"Unexpected error while calling Gemini.\nOriginal error: {exc}"
            ) from exc

        content = (response.text or "").strip()
        if not content:
            raise LlmError("Gemini returned an empty response.")
        return content

    async def reply_stream(self, messages: List[Message]) -> AsyncIterator[str]:
        """
        Like reply(), but yields text chunks as Gemini generates them
        instead of waiting for the complete response - lets the caller
        (telephony/call_session.py) start synthesizing/speaking the first
        sentence while later sentences are still being generated,
        reducing perceived latency. Uses the SDK's async client
        (self._client.aio), verified via a real call to require
        `await ...generate_content_stream(...)` first to get the async
        iterator, then `async for` over it - NOT `async for` directly on
        the call, which raises TypeError (a real mistake caught before
        shipping).
        """
        system_instruction, contents = self._to_gemini_contents(messages)
        got_any_text = False
        try:
            stream = await self._client.aio.models.generate_content_stream(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.7,
                    max_output_tokens=200,
                    thinking_config=types.ThinkingConfig(
                        thinking_level=types.ThinkingLevel.MINIMAL
                    ),
                ),
            )
            async for chunk in stream:
                if chunk.text:
                    got_any_text = True
                    yield chunk.text
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            raise LlmError(
                "Could not reach Gemini (network timeout or connection error). "
                "Check your internet connection and try again.\n"
                f"Original error: {exc}"
            ) from exc
        except APIError as exc:
            raise LlmError(self._describe_api_error(exc)) from exc
        except Exception as exc:
            raise LlmError(
                f"Unexpected error while streaming from Gemini.\nOriginal error: {exc}"
            ) from exc

        if not got_any_text:
            raise LlmError("Gemini returned an empty response.")

    @staticmethod
    def _to_gemini_contents(messages: List[Message]):
        system_instruction = None
        contents = []
        for message in messages:
            role = message["role"]
            text = message["content"]
            if role == "system":
                # Only one system prompt is expected; if more appear, keep
                # the first and fold any later ones in as regular turns.
                if system_instruction is None:
                    system_instruction = text
                    continue
                role = "user"
            gemini_role = _GEMINI_ROLE_MAP.get(role, "user")
            contents.append(
                types.Content(role=gemini_role, parts=[types.Part.from_text(text=text)])
            )
        return system_instruction, contents

    def _describe_api_error(self, exc: APIError) -> str:
        status = exc.code
        message = (exc.message or "").lower()
        if "api key not valid" in message or "api_key_invalid" in message:
            return (
                "Gemini rejected the request - the API key is invalid "
                f"(status {status}).\n"
                "Fix: check that GEMINI_API_KEY in .env is correct and active. "
                "Get/verify a key at https://aistudio.google.com/apikey"
            )
        if status in (401, 403):
            return (
                f"Gemini rejected the request as unauthorized (status {status}).\n"
                "Fix: check that GEMINI_API_KEY in .env is correct and active."
            )
        if status == 404:
            return (
                f"Gemini model '{self._model}' was not found (status 404).\n"
                "Fix: set GEMINI_MODEL in .env to a currently available model "
                "- check https://ai.google.dev/gemini-api/docs/models"
            )
        if status == 429:
            return (
                "Gemini rate limit or quota exceeded (status 429). "
                "Wait a moment, or check your Gemini API quota."
            )
        if isinstance(status, int) and status >= 500:
            return (
                f"Gemini service error (status {status}). "
                "This is likely temporary - try again shortly."
            )
        return f"Gemini request failed (status {status}): {exc}"


class ConversationManager:
    """Holds conversation history and produces the next assistant reply."""

    def __init__(self, llm: LanguageModel, system_prompt: str = SYSTEM_PROMPT) -> None:
        self._llm = llm
        self._history: List[Message] = [{"role": "system", "content": system_prompt}]

    @property
    def history(self) -> List[Message]:
        return list(self._history)

    def add_user_message(self, text: str) -> None:
        self._history.append({"role": "user", "content": text})

    def add_assistant_message(self, text: str) -> None:
        self._history.append({"role": "assistant", "content": text})

    def generate_reply(self, user_text: str) -> str:
        """Add the user's message, ask the LLM for a reply, and record it."""
        self.add_user_message(user_text)
        reply = self._llm.reply(self.history)
        self.add_assistant_message(reply)
        return reply

    async def generate_reply_stream(self, user_text: str) -> AsyncIterator[str]:
        """
        Like generate_reply(), but yields reply text chunks as the LLM
        generates them instead of waiting for the complete response. The
        full accumulated reply is still recorded into history once the
        stream finishes, exactly as generate_reply() does, so later turns
        have identical context regardless of which method was used.
        """
        self.add_user_message(user_text)
        chunks: List[str] = []
        async for chunk in self._llm.reply_stream(self.history):
            chunks.append(chunk)
            yield chunk
        full_reply = "".join(chunks).strip()
        self.add_assistant_message(full_reply)
