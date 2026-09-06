import asyncio
from typing import List, Optional

from app.conversation import ConversationManager, Message


class FakeLanguageModel:
    """Deterministic stand-in for GeminiLanguageModel, for testing without API calls."""

    def __init__(
        self,
        canned_reply: str = "బాగున్నాను, మీరు ఎలా ఉన్నారు?",
        canned_reply_chunks: Optional[List[str]] = None,
    ) -> None:
        self.canned_reply = canned_reply
        self.canned_reply_chunks = canned_reply_chunks or [canned_reply]
        self.received_histories: List[List[Message]] = []

    def reply(self, messages: List[Message]) -> str:
        self.received_histories.append(list(messages))
        return self.canned_reply

    async def reply_stream(self, messages: List[Message]):
        self.received_histories.append(list(messages))
        for chunk in self.canned_reply_chunks:
            yield chunk


def _consume_reply_stream(conversation: ConversationManager, user_text: str) -> List[str]:
    async def _collect():
        return [chunk async for chunk in conversation.generate_reply_stream(user_text)]

    return asyncio.run(_collect())


def test_system_prompt_is_first_message():
    llm = FakeLanguageModel()
    conversation = ConversationManager(llm=llm, system_prompt="TEST_SYSTEM_PROMPT")

    assert conversation.history[0] == {"role": "system", "content": "TEST_SYSTEM_PROMPT"}


def test_generate_reply_appends_user_and_assistant_turns():
    llm = FakeLanguageModel(canned_reply="assistant reply")
    conversation = ConversationManager(llm=llm, system_prompt="SYS")

    reply = conversation.generate_reply("user message")

    assert reply == "assistant reply"
    assert conversation.history == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "user message"},
        {"role": "assistant", "content": "assistant reply"},
    ]


def test_conversation_history_accumulates_across_turns():
    llm = FakeLanguageModel(canned_reply="ok")
    conversation = ConversationManager(llm=llm, system_prompt="SYS")

    conversation.generate_reply("first")
    conversation.generate_reply("second")

    assert len(conversation.history) == 5  # system + 2 * (user + assistant)
    assert conversation.history[1]["content"] == "first"
    assert conversation.history[3]["content"] == "second"


def test_llm_receives_full_history_including_new_user_message():
    llm = FakeLanguageModel(canned_reply="ok")
    conversation = ConversationManager(llm=llm, system_prompt="SYS")

    conversation.generate_reply("hello")

    assert len(llm.received_histories) == 1
    sent_messages = llm.received_histories[0]
    assert sent_messages[-1] == {"role": "user", "content": "hello"}


def test_history_property_returns_copy_not_internal_reference():
    llm = FakeLanguageModel()
    conversation = ConversationManager(llm=llm, system_prompt="SYS")

    history_copy = conversation.history
    history_copy.append({"role": "user", "content": "should not persist"})

    assert len(conversation.history) == 1


# --- generate_reply_stream (async streaming) ------------------------------


def test_generate_reply_stream_yields_each_chunk():
    llm = FakeLanguageModel(canned_reply_chunks=["నేను", " బాగున్నాను"])
    conversation = ConversationManager(llm=llm, system_prompt="SYS")

    chunks = _consume_reply_stream(conversation, "hello")

    assert chunks == ["నేను", " బాగున్నాను"]


def test_generate_reply_stream_records_full_accumulated_reply_in_history():
    llm = FakeLanguageModel(canned_reply_chunks=["నేను", " బాగున్నాను"])
    conversation = ConversationManager(llm=llm, system_prompt="SYS")

    _consume_reply_stream(conversation, "hello")

    assert conversation.history == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "నేను బాగున్నాను"},
    ]


def test_generate_reply_stream_llm_receives_full_history_including_new_message():
    llm = FakeLanguageModel(canned_reply_chunks=["ok"])
    conversation = ConversationManager(llm=llm, system_prompt="SYS")

    _consume_reply_stream(conversation, "hello")

    assert len(llm.received_histories) == 1
    assert llm.received_histories[0][-1] == {"role": "user", "content": "hello"}


def test_generate_reply_stream_across_multiple_turns_accumulates_context():
    llm = FakeLanguageModel(canned_reply_chunks=["ok"])
    conversation = ConversationManager(llm=llm, system_prompt="SYS")

    _consume_reply_stream(conversation, "first")
    _consume_reply_stream(conversation, "second")

    assert len(conversation.history) == 5  # system + 2 * (user + assistant)
