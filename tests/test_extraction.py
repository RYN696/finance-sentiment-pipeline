import json

import pytest
from pydantic import ValidationError

from finsent.extraction import entities
from finsent.extraction.schema import ArticleExtraction, inline_json_schema

ARTICLE = {
    "article_id": "a1",
    "title": "Viking Fund Grows Holdings in TotalEnergies SE Sponsored ADR",
    "text": "Viking Fund Management LLC increased its stake in TotalEnergies by 12% in the second quarter. "
            "Analysts warn that the conflict in the Strait of Hormuz could disrupt deliveries.",
    "source_name": "alphavantage",
    "entreprise_cible": "TotalEnergies",
}

GOOD_ANSWER = {
    "companies": [
        {"name": "TotalEnergies SE Sponsored ADR", "role": "subject", "sentiment": "positive",
         "justification": "A fund increased its stake.",
         "evidence": "Viking Fund Management LLC increased its stake in TotalEnergies"},
        {"name": "Viking Fund Management LLC", "role": "investor", "sentiment": "neutral",
         "justification": "It is the buyer.", "evidence": "increased its stake in TotalEnergies by 12%"},
        # Same company as the first one: dropped as a duplicate
        {"name": "TotalEnergies", "role": "subject", "sentiment": "positive",
         "justification": "Duplicate.", "evidence": "increased its stake in TotalEnergies"},
    ],
    "events": [
        {"type": "institutional_trading", "description": "Viking raised its stake by 12%",
         "evidence": "Viking Fund Management LLC increased its stake"},
    ],
    "risks": [
        {"type": "geopolitical", "description": "Hormuz conflict may disrupt deliveries",
         "evidence": "the conflict in the Strait of Hormuz could disrupt deliveries"},
        {"type": "market", "description": "Market volatility", "evidence": "markets are very volatile"},  # invented
    ],
}


def test_schema_accepts_a_valid_answer_and_rejects_unknown_values():
    ArticleExtraction.model_validate(GOOD_ANSWER)
    bad = json.loads(json.dumps(GOOD_ANSWER))
    bad["companies"][0]["role"] = "owner"
    with pytest.raises(ValidationError):
        ArticleExtraction.model_validate(bad)


def test_json_schema_sent_to_the_model_has_no_references():
    schema = inline_json_schema(ArticleExtraction)
    assert "$ref" not in json.dumps(schema) and "$defs" not in schema
    company = schema["properties"]["companies"]["items"]
    assert company["properties"]["role"]["enum"] == ["subject", "investor", "competitor", "partner", "mentioned"]


@pytest.mark.parametrize("evidence, expected", [
    ("increased its stake in TotalEnergies by 12%", True),
    ("INCREASED its stake  in TotalEnergies, by 12%!", True),      # case, spacing and punctuation differ
    ("Viking Fund Management LLC increased ... the second quarter", True),  # shortened with "..."
    ("Viking Fund Management LLC increased ... the third quarter", False),
    ("markets are very volatile", False),                            # not in the article
    ("TotalEnergies", False),                                         # too short to prove anything
    ("", False),
    ("Viking Fund Management increased its stake in TotalEnergies by 12%", True),  # one article word skipped
    ("Viking Fund increased its stake in TotalEnergies by 12% in the quarter", True),  # three skipped
    ("Viking increased its stake in TotalEnergies by 12% in the quarter", False),     # too many skipped
    ("Viking Fund Management LLC increased its stake in TotalEnergies by 15%", False),  # a number changed
    ("Analysts warn that the war in the Strait of Hormuz could disrupt deliveries", False),  # a word changed
    ("Viking Fund Management LLC strongly increased its stake", False),              # a word added
])
def test_is_quoted(evidence, expected):
    assert entities.is_quoted(evidence, entities.article_text(ARTICLE)) is expected


def test_extract_article_links_companies_and_checks_quotes(monkeypatch):
    prompts = []

    def fake_generate(prompt, model, json_schema):
        prompts.append(prompt)
        assert json_schema == entities.JSON_SCHEMA
        return json.dumps(GOOD_ANSWER)
    monkeypatch.setattr(entities, "generate", fake_generate)

    extraction, error = entities.extract_article(ARTICLE, model="m")

    assert error is None
    assert "collected for this company: TotalEnergies" in prompts[0]
    subject, investor = extraction["companies"]  # the duplicate was dropped
    assert (subject["linked_company"], subject["ticker"], subject["sector"]) == ("TotalEnergies", "TTE", "Energy")
    assert investor["linked_company"] is None and investor["role"] == "investor"
    assert [r["evidence_verified"] for r in extraction["risks"]] == [True, False]


def test_invalid_answer_is_retried_with_the_error(monkeypatch):
    answers = iter(["not json", "```json\n" + json.dumps(GOOD_ANSWER) + "\n```"])
    prompts = []

    def fake_generate(prompt, model, json_schema):
        prompts.append(prompt)
        return next(answers)
    monkeypatch.setattr(entities, "generate", fake_generate)

    extraction, error = entities.extract_article(ARTICLE, model="m")

    assert error is None and extraction["companies"]
    assert "Your previous answer was not valid" in prompts[1]


def test_two_invalid_answers_give_an_error(monkeypatch):
    monkeypatch.setattr(entities, "generate", lambda prompt, model, json_schema: '{"companies": "none"}')
    extraction, error = entities.extract_article(ARTICLE, model="m")
    assert extraction is None
    assert "companies" in error


def test_run_saves_records_and_resumes(tmp_path, monkeypatch, capsys):
    processed = tmp_path / "processed"
    processed.mkdir()
    second = {**ARTICLE, "article_id": "a2", "entreprise_cible": "Unlisted Co"}
    (processed / "articles_canonical.json").write_text(json.dumps([ARTICLE, second]), encoding="utf-8")
    monkeypatch.setattr(entities, "PROCESSED_DIR", processed)
    calls = []

    def fake_generate(prompt, model, json_schema):
        calls.append(model)
        return json.dumps(GOOD_ANSWER)
    monkeypatch.setattr(entities, "generate", fake_generate)
    output = tmp_path / "entities.json"

    entities.run(output_path=output, model="m")
    records = json.loads(output.read_text(encoding="utf-8"))

    first = records[0]
    assert (first["ticker"], first["sector"], first["target_sentiment"]) == ("TTE", "Energy", "positive")
    assert (first["model"], first["error"]) == ("m", None)
    assert records[1]["sector"] is None and records[1]["target_sentiment"] is None
    assert "Evidence quotes found in the article: 8/10 (80%)" in capsys.readouterr().out

    entities.run(output_path=output, model="m", resume=True)
    assert len(calls) == 2  # nothing left to do on resume


def test_companies_the_article_never_names_are_removed(monkeypatch):
    answer = json.loads(json.dumps(GOOD_ANSWER))
    # Told the article was collected for Apple, a model may list Apple with a real quote about something else
    answer["companies"].append({"name": "Apple", "role": "mentioned", "sentiment": "neutral",
                                "justification": "Invented.", "evidence": "increased its stake in TotalEnergies"})
    monkeypatch.setattr(entities, "generate", lambda prompt, model, json_schema: json.dumps(answer))

    extraction, _ = entities.extract_article({**ARTICLE, "entreprise_cible": "Apple"}, model="m")
    record = entities.build_record({**ARTICLE, "entreprise_cible": "Apple"}, extraction, None, "m")

    assert "Apple" not in [c["name"] for c in extraction["companies"]]
    assert record["target_sentiment"] is None

