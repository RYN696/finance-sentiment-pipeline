from finsent.rag.chunking import split_into_chunks, split_sentences


def test_split_sentences_keeps_decimals_and_abbreviations():
    text = (
        "Revenue reached $94.9 billion this quarter. "
        "Margins rose 3.5% year over year. "
        "Holders include Vanguard Group Inc., and BlackRock."
    )
    assert split_sentences(text) == [
        "Revenue reached $94.9 billion this quarter.",
        "Margins rose 3.5% year over year.",
        "Holders include Vanguard Group Inc., and BlackRock.",
    ]


def test_split_sentences_handles_question_and_exclamation_marks():
    text = "Will the merger close this year? Analysts say yes! Shares rose."
    assert split_sentences(text) == [
        "Will the merger close this year?",
        "Analysts say yes!",
        "Shares rose.",
    ]


def test_split_sentences_drops_very_short_fragments():
    assert split_sentences("Ok. Fine. The stock closed higher on Friday.") == [
        "The stock closed higher on Friday.",
    ]


def test_split_into_chunks_groups_sentences():
    text = "First sentence is here. Second sentence is here. Third sentence is here."
    assert split_into_chunks(text, sentences_per_chunk=2) == [
        "First sentence is here. Second sentence is here.",
        "Third sentence is here.",
    ]


def test_split_into_chunks_empty_text():
    assert split_into_chunks("") == []
