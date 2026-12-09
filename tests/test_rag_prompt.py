from finsent.justification import rag


def test_every_model_uses_the_same_prompt():
    passages = [{"chunk_text": "Revenue rose 10%."}, {"chunk_text": "Margins improved."}]
    prompt = rag.build_prompt("ACME beats estimates.", "positive", passages)

    assert "Sentiment classification: positive" in prompt
    assert "ACME beats estimates." in prompt
    assert "- Evidence 1: Revenue rose 10%.\n- Evidence 2: Margins improved." in prompt
    assert "{" not in prompt  # every placeholder was filled


def test_prompt_without_evidence():
    prompt = rag.build_prompt("Text.", "neutral", [])
    assert "No additional evidence found." in prompt


def test_generate_rag_justification_strips_markdown(monkeypatch):
    calls = {}

    def fake_search(text, target_company=None, k=5, exclude_article_id=None):
        calls["search"] = (target_company, exclude_article_id)
        return [{"chunk_text": "Passage."}]

    def fake_generate(model, prompt, options):
        calls["generate"] = (model, options)
        return {"response": "Justification: **Strong** demand."}

    monkeypatch.setattr(rag, "search_similar_passages", fake_search)
    monkeypatch.setattr(rag.ollama, "generate", fake_generate)

    for key, config in rag.MODEL_CONFIGS.items():
        answer, passages = rag.generate_rag_justification(config, "Text.", "positive", "ACME", "id-1")
        assert answer == "Justification: Strong demand."
        assert calls["search"] == ("ACME", "id-1")  # the article's own passages are excluded
        assert calls["generate"] == (config["ollama_model"], rag.LLM_OPTIONS)
