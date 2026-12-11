import json

from finsent.sentiment import llm_sentiment


def test_every_model_gets_the_same_prompt_and_schema(monkeypatch):
    calls = []

    def fake_generate(prompt, model, json_schema):
        calls.append((prompt, model, json_schema))
        return json.dumps({"sentiment": "positive", "justification": "Earnings beat estimates."})
    monkeypatch.setattr(llm_sentiment, "generate", fake_generate)

    for config in llm_sentiment.MODEL_CONFIGS.values():
        llm_sentiment.classify("ACME beats estimates.", config["model"])

    assert len({prompt for prompt, _, _ in calls}) == 1  # one prompt, whatever the model
    assert [model for _, model, _ in calls] == [c["model"] for c in llm_sentiment.MODEL_CONFIGS.values()]
    assert all(schema == llm_sentiment.JSON_SCHEMA for _, _, schema in calls)


def test_classify_reads_the_json_answer(monkeypatch):
    answer = '```json\n{"sentiment": "negative", "justification": " Losses widened. "}\n```'
    monkeypatch.setattr(llm_sentiment, "generate", lambda prompt, model, json_schema: answer)
    assert llm_sentiment.classify("Text.", "m") == (answer, "negative", "Losses widened.")


def test_classify_falls_back_to_text_answers(monkeypatch):
    answer = "**Sentiment:** neutral\nJustification: Nothing changed."
    monkeypatch.setattr(llm_sentiment, "generate", lambda prompt, model, json_schema: answer)
    assert llm_sentiment.classify("Text.", "m") == (answer, "neutral", "Nothing changed.")


def test_run_writes_the_fields_read_by_the_benchmark(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    processed.mkdir()
    article = {"article_id": "a", "title": "T", "text": "Body.", "source_name": "s", "entreprise_cible": "ACME",
               "native_sentiment_label": "Bullish", "native_sentiment_score": 0.4}
    (processed / "articles_canonical.json").write_text(json.dumps([article]), encoding="utf-8")
    monkeypatch.setattr(llm_sentiment, "PROCESSED_DIR", processed)
    monkeypatch.setattr(llm_sentiment, "classify", lambda text, model: ("raw", "positive", "Why."))

    record = llm_sentiment.run("financellama", output_path=tmp_path / "out.json")[0]

    assert (record["financellama_label"], record["financellama_justification"]) == ("positive", "Why.")
    assert (record["native_sentiment_label"], record["native_sentiment_score"]) == ("Bullish", 0.4)
