import json

from finsent.sentiment import llm_sentiment
from finsent.utils.checkpoint import done_ids, load_results, save_results


def test_save_then_resume_returns_saved_results(tmp_path):
    path = tmp_path / "out" / "results.json"  # the folder does not exist yet
    save_results([{"article_id": "a"}, {"article_id": "b"}], path)

    results = load_results(path, resume=True)

    assert results == [{"article_id": "a"}, {"article_id": "b"}]
    assert done_ids(results) == {"a", "b"}
    assert not path.with_name("results.json.tmp").exists()


def test_without_resume_starts_empty(tmp_path):
    path = tmp_path / "results.json"
    save_results([{"article_id": "a"}], path)
    assert load_results(path, resume=False) == []


def test_resume_with_no_saved_file_starts_empty(tmp_path):
    assert load_results(tmp_path / "missing.json", resume=True) == []


def make_articles(processed_dir, ids):
    processed_dir.mkdir()
    articles = [{"article_id": i, "title": f"Title {i}", "text": "Body.", "source_name": "src",
                 "entreprise_cible": "ACME"} for i in ids]
    (processed_dir / "articles_canonical.json").write_text(json.dumps(articles), encoding="utf-8")


def test_mistral_run_resume_only_processes_missing_articles(tmp_path, monkeypatch):
    make_articles(tmp_path / "processed", ["a", "b", "c"])
    monkeypatch.setattr(llm_sentiment, "PROCESSED_DIR", tmp_path / "processed")
    calls = []

    def fake_classify(text, model):
        calls.append(text)
        return "answer", "positive", "fake."
    monkeypatch.setattr(llm_sentiment, "classify", fake_classify)

    output = tmp_path / "sentiment_mistral.json"
    # An interrupted run that saved article "a" only
    save_results([{"article_id": "a", "mistral_label": "negative"}], output)

    results = llm_sentiment.run("mistral", output_path=output, resume=True)

    assert calls == ["Title b Body.", "Title c Body."]
    assert [r["article_id"] for r in results] == ["a", "b", "c"]
    assert results[0]["mistral_label"] == "negative"  # the saved result is kept
    assert json.loads(output.read_text(encoding="utf-8")) == results


def test_mistral_run_without_resume_redoes_everything(tmp_path, monkeypatch):
    make_articles(tmp_path / "processed", ["a", "b"])
    monkeypatch.setattr(llm_sentiment, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(llm_sentiment, "classify", lambda text, model: ("answer", "neutral", ""))

    output = tmp_path / "sentiment_mistral.json"
    save_results([{"article_id": "a", "mistral_label": "negative"}], output)

    results = llm_sentiment.run("mistral", output_path=output)

    assert [(r["article_id"], r["mistral_label"]) for r in results] == [("a", "neutral"), ("b", "neutral")]
