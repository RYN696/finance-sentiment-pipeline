import pytest

from finsent.utils.parsing import (
    clean_risks,
    extract_field,
    extract_justification,
    extract_label,
    normalize_label,
    strip_markdown,
)


@pytest.mark.parametrize("response, expected", [
    ("Sentiment: Positive\nJustification: strong earnings.", "positive"),
    ("**Sentiment:** negative", "negative"),
    ("Sentiment: [Neutral]", "neutral"),
    ('Sentiment: "mixed"', "mixed"),
    # Missing line break: must not return "neutraljustification"
    ("Sentiment: neutralJustification: nothing new", "neutral"),
    # Finance-Llama style answers without the "Sentiment:" prefix
    ("Neutral\nThe article reports...", "neutral"),
    ("Positive sentiment due to higher revenue.", "positive"),
    ("**Negative** outlook after the recall.", "negative"),
])
def test_extract_label_finds_label(response, expected):
    assert extract_label(response) == expected


@pytest.mark.parametrize("response", [
    "The company reported results this quarter.",
    "",
    # A label word in the middle of free text is not a prediction
    "Analysts were not positive about it.",
])
def test_extract_label_returns_non_detecte_when_no_label(response):
    assert extract_label(response) == "non_detecte"


def test_extract_justification_keeps_multiline_text():
    response = "Sentiment: positive\nJustification: Revenue grew.\nMargins improved."
    assert extract_justification(response) == "Revenue grew.\nMargins improved."


def test_extract_justification_missing():
    assert extract_justification("Sentiment: positive") == ""


@pytest.mark.parametrize("label, expected", [
    ("positive", "positive"),
    ("Negative", "negative"),
    ("neutral", "neutral"),
    ("mixed", "neutral"),
    ("neutraljustification", "neutral"),
    ("non_detecte", None),
    ("", None),
    (None, None),
])
def test_normalize_label(label, expected):
    assert normalize_label(label) == expected


def test_extract_field():
    response = "Entreprise: Apple Inc.\nSecteur: Technology\n"
    assert extract_field(response, "Secteur") == "Technology"
    assert extract_field(response, "Risques") == ""


@pytest.mark.parametrize("text, expected", [
    ("Aucun", "Aucun"),
    ("aucun risque identifié", "Aucun"),
    ("Supply chain delays", "Supply chain delays"),
])
def test_clean_risks(text, expected):
    assert clean_risks(text) == expected


def test_strip_markdown():
    assert strip_markdown("**Bold** and *italic*") == "Bold and italic"
