import json

from finsent.evaluation import llm_judge
from finsent.justification import justify


def test_prompt_with_evidence():
    passages = [{"chunk_text": "Revenue rose 10%."}, {"chunk_text": "Margins improved."}]
    prompt = justify.build_prompt("ACME beats estimates.", "positive", passages)

    assert "Sentiment classification: positive" in prompt
    assert "ACME beats estimates." in prompt
    assert "- Evidence 1: Revenue rose 10%.\n- Evidence 2: Margins improved." in prompt
    assert "{" not in prompt  # every placeholder was filled


def test_plain_and_rag_prompts_differ_only_by_the_evidence():
    passages = [{"chunk_text": "Revenue rose 10%."}]
    plain = justify.build_prompt("Text.", "neutral", [])
    rag = justify.build_prompt("Text.", "neutral", passages)
    assert justify.NO_EVIDENCE in plain
    assert plain.replace(justify.NO_EVIDENCE, justify.build_evidence_block(passages)) == rag


def test_justify_cleans_the_answer_and_uses_the_model(monkeypatch):
    calls = []

    def fake_generate(prompt, model):
        calls.append(model)
        return "Justification: **Strong** demand."
    monkeypatch.setattr(justify, "generate", fake_generate)

    for config in justify.MODEL_CONFIGS.values():
        assert justify.justify(config, "Text.", "positive", []) == "Strong demand."
    assert calls == [c["model"] for c in justify.MODEL_CONFIGS.values()]


def test_empty_answer_is_asked_again(monkeypatch):
    answers = iter(["  ", "Demand is strong."])
    prompts = []

    def fake_generate(prompt, model):
        prompts.append(prompt)
        return next(answers)
    monkeypatch.setattr(justify, "generate", fake_generate)

    assert justify.justify(justify.MODEL_CONFIGS["llama"], "Text.", "positive", []) == "Demand is strong."
    assert prompts[1] != prompts[0]  # the second prompt differs, or temperature 0 would repeat the answer


def test_run_retrieves_evidence_only_in_rag_mode(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "articles_canonical.json").write_text(
        json.dumps([{"article_id": "a", "title": "T", "text": "Body."}]), encoding="utf-8")
    labels = tmp_path / "sentiment_mistral.json"
    labels.write_text(json.dumps([{"article_id": "a", "title": "T", "source_name": "s",
                                   "entreprise_cible": "ACME", "mistral_label": "positive"}]), encoding="utf-8")
    monkeypatch.setattr(justify, "PROCESSED_DIR", processed)
    monkeypatch.setitem(justify.MODEL_CONFIGS["mistral"], "input_path", labels)
    monkeypatch.setattr(justify, "generate", lambda prompt, model: "Sales rose.")
    searches = []

    def fake_retrieve(text, target_company, article_id):
        searches.append((target_company, article_id))
        return [{"chunk_text": "Passage."}]
    monkeypatch.setattr(justify, "retrieve", fake_retrieve)

    plain = justify.run("mistral", "plain", output=tmp_path / "plain.json")
    rag = justify.run("mistral", "rag", output=tmp_path / "rag.json")

    assert searches == [("ACME", "a")]  # only the RAG run searched, excluding the article itself
    assert plain[0]["mistral_justification"] == "Sales rose." and plain[0]["evidence_used"] == []
    assert rag[0]["mistral_justification_rag"] == "Sales rose." and rag[0]["evidence_used"] == ["Passage."]
    assert json.loads((tmp_path / "rag.json").read_text(encoding="utf-8")) == rag


def test_the_judge_evaluates_the_six_justification_files():
    expected = {
        "llama": "llama_justifications.json",
        "llama_rag": "llama_justifications_rag.json",
        "mistral": "mistral_justifications.json",
        "mistral_rag": "mistral_justifications_rag.json",
        "financellama": "financellama_justifications.json",
        "financellama_rag": "financellama_justifications_rag.json",
    }
    assert {c["name"]: c["path"].name for c in llm_judge.CONFIGS} == expected
