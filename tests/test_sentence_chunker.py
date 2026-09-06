from telephony.sentence_chunker import SentenceChunker


def test_single_delta_containing_one_complete_sentence():
    chunker = SentenceChunker()
    sentences = chunker.feed("అవునా రా!")
    assert sentences == ["అవునా రా!"]


def test_sentence_split_across_multiple_deltas():
    chunker = SentenceChunker()
    assert chunker.feed("నేను") == []
    assert chunker.feed(" బాగున్నాను") == []
    assert chunker.feed(" రా!") == ["నేను బాగున్నాను రా!"]


def test_multiple_complete_sentences_in_one_delta():
    chunker = SentenceChunker()
    sentences = chunker.feed("అవునా రా! ఏమైంది?")
    assert sentences == ["అవునా రా!", "ఏమైంది?"]


def test_partial_trailing_text_held_until_next_feed():
    chunker = SentenceChunker()
    sentences = chunker.feed("అవునా రా! ఇంకా ఏదో")
    assert sentences == ["అవునా రా!"]
    # "ఇంకా ఏదో" has no terminal punctuation yet - held in buffer
    more = chunker.feed(" చెప్పు?")
    assert more == ["ఇంకా ఏదో చెప్పు?"]


def test_flush_returns_remaining_unterminated_text():
    chunker = SentenceChunker()
    chunker.feed("ఇది పూర్తి కాలేదు")
    assert chunker.flush() == "ఇది పూర్తి కాలేదు"


def test_flush_returns_none_when_nothing_pending():
    chunker = SentenceChunker()
    chunker.feed("పూర్తి వాక్యం.")
    assert chunker.flush() is None


def test_flush_resets_state_for_reuse():
    chunker = SentenceChunker()
    chunker.feed("మొదటిది")
    chunker.flush()
    assert chunker.feed("రెండోది.") == ["రెండోది."]


def test_english_sentence_terminators():
    chunker = SentenceChunker()
    sentences = chunker.feed("Hi there! How are you?")
    assert sentences == ["Hi there!", "How are you?"]


def test_ellipsis_treated_as_one_terminator_not_split_mid_run():
    chunker = SentenceChunker()
    sentences = chunker.feed("హాయ్... ఎలా ఉన్నావ్?")
    assert sentences == ["హాయ్...", "ఎలా ఉన్నావ్?"]


def test_empty_delta_is_a_noop():
    chunker = SentenceChunker()
    assert chunker.feed("") == []


def test_realistic_streaming_sequence_matches_gemini_delta_pattern():
    """Mirrors a real observed Gemini stream shape (a few chunks, not one word at a time)."""
    chunker = SentenceChunker()
    collected = []
    for delta in ["నేను", " కూడా చాలా బాగున్నాను రా! ఏంటి విశేషాలు? ఏం చేస్తున్న", "ావ్?"]:
        collected.extend(chunker.feed(delta))
    # The third delta completes the third sentence too, so all three come
    # back through feed() and nothing is left for flush().
    assert collected == ["నేను కూడా చాలా బాగున్నాను రా!", "ఏంటి విశేషాలు?", "ఏం చేస్తున్నావ్?"]
    assert chunker.flush() is None
