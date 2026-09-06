import pytest

from app.prompts import SYSTEM_PROMPT, is_exit_phrase


def test_system_prompt_warns_against_blaming_typing_for_unclear_speech():
    """
    Regression test for a real conversation where Gemini received garbled
    STT output and (a) invented a whole storyline involving a person named
    "శివ" that the user never actually said, and (b) told the user they
    made a "typing mistake" - nonsensical for a voice-only conversation.
    The system prompt must tell the model that unclear input is a speech
    recognition issue, not a typo, and to ask for clarification instead of
    fabricating context.
    """
    assert "టైపింగ్" in SYSTEM_PROMPT
    assert "సరిగ్గా వినిపించలేదు" in SYSTEM_PROMPT


@pytest.mark.parametrize(
    "text",
    [
        "goodbye",
        "Goodbye!",
        "ok bye",
        "I want to stop now",
        "please exit",
        "that's enough for today",
        "ఇక చాలు",
        "నేను వెళ్ళాలి ఇప్పుడు",
        "బై బై",
        "ఆపండి ప్లీజ్",
        "సరే బాయ్",
        "హేయ్ గుడ్ బాయ్",
    ],
)
def test_detects_exit_phrases(text):
    assert is_exit_phrase(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "నేను బాగున్నాను",
        "hello, how are you",
        "నాకు సినిమాలు అంటే ఇష్టం",
        "tell me about your day",
        "",
    ],
)
def test_does_not_flag_normal_speech(text):
    assert is_exit_phrase(text) is False


def test_handles_none_gracefully():
    assert is_exit_phrase(None) is False


def test_weak_exit_verb_embedded_in_long_sentence_is_not_a_false_positive():
    """
    Regression test for a real conversation: the user answered a question
    about weekend plans with "అవును మా ఇంటికి వెళ్ళాలి అని అర్థం చేశాను"
    ("yes, I understood [we] need to go home"). "వెళ్ళాలి" is a common
    Telugu verb (need to go) that used to end the call as a false positive
    whenever it appeared anywhere in a sentence. It should only be treated
    as a goodbye signal in short utterances that are mostly just that verb.
    """
    assert is_exit_phrase("అవును మా ఇంటికి వెళ్ళాలి అని అర్థం చేశాను") is False


def test_weak_exit_verb_still_detected_in_short_utterance():
    assert is_exit_phrase("మా ఇంటికి వెళ్ళాలి") is True


def test_bye_transliteration_detected_regardless_of_length():
    """
    Regression test for a real conversation: Sarvam STT (te-IN) transcribes
    the English loanword "bye" phonetically as "బాయ్", not as the literal
    Telugu transliteration "బై". Saying "bye" repeatedly did not end the
    call until this spelling was added. Unlike the weak verbs above, this
    is unambiguous enough to treat as a strong signal at any sentence length.
    """
    assert is_exit_phrase("సరే బాయ్ నేను పెట్టే సొన్నాను డీలీ") is True


def test_ambiguous_loanwords_need_short_utterance_to_count_as_exit():
    # "బస్ స్టాప్ దగ్గర ఉన్నాను" (I'm near the bus stop) - a place
    # reference, not a request to end the call - should NOT match even
    # though it contains "స్టాప్".
    assert is_exit_phrase("నేను బస్ స్టాప్ దగ్గర ఉన్నాను, రెండు నిమిషాల్లో వస్తాను") is False
    # A short, standalone "స్టాప్" is ambiguous but plausible as "stop".
    assert is_exit_phrase("స్టాప్") is True
