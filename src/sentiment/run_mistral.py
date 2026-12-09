import json
import sys
from pathlib import Path
import ollama

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DIR, MISTRAL_RESULTS, SENTIMENTS_DIR, MODEL_MISTRAL
from utils.text_parsing import extract_label, extract_justification

PROMPT_TEMPLATE = """You are a financial analyst classifying the sentiment of a news article for investors.

Rules:
- Use "neutral" ONLY if the article truly contains no meaningful positive or negative financial signal (e.g. purely factual disclosures with no impact).
- If the article contains ANY positive financial signal (earnings beat, dividend increase, buy rating, expansion, growth, contract win), classify it as "positive", even if mentioned alongside neutral information.
- If the article contains ANY negative financial signal (cuts, losses, impairment, downgrade, missed expectations), classify it as "negative", even if the company frames it positively.
- Do not soften your classification just because the company uses reassuring language. Focus on the actual financial facts.
- Avoid defaulting to "neutral" as a safe choice — only use it when truly justified.

Respond in this exact format:
Sentiment: [positive/negative/neutral]
Justification: [1-2 sentences explaining why]

Article: {text}"""

def analyze_sentiment(text):
    prompt = PROMPT_TEMPLATE.format(text=text)
    response = ollama.generate(model=MODEL_MISTRAL, prompt=prompt)
    return response["response"]

def run(output_path=None):
    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    print(f"Processing {len(articles)} articles with Mistral...")
    results = []
    output_path = output_path or MISTRAL_RESULTS
    SENTIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    for i, article in enumerate(articles):
        text = f"{article['title']} {article['text']}"
        answer = analyze_sentiment(text)

        results.append({
            "article_id": article["article_id"],
            "title": article["title"],
            "source_name": article["source_name"],
            "entreprise_cible": article["entreprise_cible"],
            "native_sentiment_label": article.get("native_sentiment_label"),
            "mistral_reponse": answer,
            "mistral_label": extract_label(answer),
            "mistral_justification": extract_justification(answer)
        })

        print(f"  [{i + 1}/{len(articles)}] {article['entreprise_cible']} ({article['source_name']}) -> {results[-1]['mistral_label']}")

        if (i + 1) % 20 == 0:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone! {len(results)} results saved to {output_path}")
    return results

if __name__ == "__main__":
    run()
