import json

import pytest

from finsent.evaluation.benchmark_sentiment import compare_method, convert_native


@pytest.mark.parametrize("label, score, expected", [
    ("Bullish", None, "positive"),
    ("Somewhat-Bullish", None, "positive"),
    ("Bearish", None, "negative"),
    ("Somewhat-Bearish", None, "negative"),
    ("Neutral", None, "neutral"),
    # The label wins over the score when both are present
    ("Bearish", 0.9, "negative"),
    (None, 0.5, "positive"),
    (None, -0.5, "negative"),
    (None, 0.15, "neutral"),
    (None, -0.15, "neutral"),
    (None, 0.0, "neutral"),
    (None, None, None),
])
def test_convert_native(label, score, expected):
    assert convert_native(label, score) == expected


def write_predictions(tmp_path, predictions):
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps(predictions), encoding="utf-8")
    return path


def test_compare_method_perfect_agreement(tmp_path):
    native = {"a": "positive", "b": "negative", "c": "neutral"}
    path = write_predictions(tmp_path, [
        {"article_id": "a", "label": "positive"},
        {"article_id": "b", "label": "negative"},
        {"article_id": "c", "label": "mixed"},  # mixed counts as neutral
    ])

    result = compare_method("Test", path, "label", native)

    assert result == {
        "methode": "Test",
        "n_articles": 3,
        "accuracy": 1.0,
        "macro_f1": 1.0,
        "cohen_kappa": 1.0,
        "mcc": 1.0,
    }


def test_compare_method_skips_unusable_and_unreferenced(tmp_path, capsys):
    native = {"a": "positive", "b": "negative", "c": "negative"}
    path = write_predictions(tmp_path, [
        {"article_id": "a", "label": "positive"},
        {"article_id": "b", "label": "negative"},
        {"article_id": "c", "label": "non_detecte"},  # unusable prediction
        {"article_id": "z", "label": "negative"},     # no native reference
    ])

    result = compare_method("Test", path, "label", native)

    assert result["n_articles"] == 2
    assert "1 unusable prediction(s) skipped" in capsys.readouterr().out


def test_compare_method_partial_agreement(tmp_path):
    native = {"a": "positive", "b": "negative", "c": "positive", "d": "negative"}
    path = write_predictions(tmp_path, [
        {"article_id": "a", "label": "positive"},
        {"article_id": "b", "label": "negative"},
        {"article_id": "c", "label": "negative"},
        {"article_id": "d", "label": "negative"},
    ])

    result = compare_method("Test", path, "label", native)

    assert result["accuracy"] == 0.75
    assert result["cohen_kappa"] == 0.5


def test_compare_method_no_overlap_returns_none(tmp_path):
    path = write_predictions(tmp_path, [{"article_id": "x", "label": "positive"}])
    assert compare_method("Test", path, "label", {"a": "positive"}) is None
