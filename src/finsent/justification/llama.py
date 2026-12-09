"""Justifications without RAG: Llama 3.1 explains each FinBERT label using only the article itself
(the "Llama3.1" method in the justification benchmark)."""
import json
import ollama

from finsent.config import FINBERT_RESULTS, FINBERT_JUSTIFICATIONS, JUSTIFICATIONS_DIR, PROCESSED_DIR, MODEL_LLAMA3

def justify_sentiment(text, label):
    prompt = f"""FinBERT classified this financial news article as "{label}".
Explain in 1-2 sentences, in English only, why this sentiment is consistent with the article's content.
Respond only with the justification in English, without repeating the label.

Article: {text}"""
    response = ollama.generate(model=MODEL_LLAMA3, prompt=prompt)
    return response["response"].strip()

def run(finbert_results_path=None, articles_path=None, output_path=None):
    finbert_results_path = finbert_results_path or FINBERT_RESULTS
    articles_path = articles_path or (PROCESSED_DIR / "articles_canonical.json")
    output_path = output_path or FINBERT_JUSTIFICATIONS

    with open(finbert_results_path, "r", encoding="utf-8") as f:
        finbert_data = json.load(f)
    with open(articles_path, "r", encoding="utf-8") as f:
        articles = json.load(f)

    text_by_id = {a["article_id"]: f"{a['title']} {a['text']}" for a in articles}

    results = []
    JUSTIFICATIONS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Generating justifications for {len(finbert_data)} FinBERT articles...")

    for i, article in enumerate(finbert_data):
        text = text_by_id.get(article["article_id"], article["title"])
        justification = justify_sentiment(text, article["finbert_label"])

        results.append({
            "article_id": article["article_id"],
            "title": article["title"],
            "source_name": article["source_name"],
            "entreprise_cible": article["entreprise_cible"],
            "native_sentiment_label": article.get("native_sentiment_label"),
            "native_sentiment_score": article.get("native_sentiment_score"),
            "finbert_label": article["finbert_label"],
            "finbert_justification": justification,
            "text": text_by_id.get(article["article_id"], "")
        })

        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(finbert_data)} articles processed...")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone! {len(results)} justifications saved to {output_path}")
    return results

if __name__ == "__main__":
    run()
