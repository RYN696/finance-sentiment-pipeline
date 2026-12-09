import json
import ollama

from finsent.config import LLM_OPTIONS, PROCESSED_DIR, MISTRAL_RESULTS, MODEL_MISTRAL
from finsent.utils.checkpoint import done_ids, load_results, parse_resume_flag, save_results
from finsent.utils.parsing import extract_label, extract_justification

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
    response = ollama.generate(model=MODEL_MISTRAL, prompt=prompt, options=LLM_OPTIONS)
    return response["response"]

def run(output_path=None, resume=False):
    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    print(f"Processing {len(articles)} articles with Mistral...")
    output_path = output_path or MISTRAL_RESULTS
    results = load_results(output_path, resume)
    done = done_ids(results)

    for i, article in enumerate(articles):
        if article["article_id"] in done:
            continue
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

        save_results(results, output_path)
        print(f"  [{i + 1}/{len(articles)}] {article['entreprise_cible']} ({article['source_name']}) -> {results[-1]['mistral_label']}")

    save_results(results, output_path)
    print(f"\nDone! {len(results)} results saved to {output_path}")
    return results

if __name__ == "__main__":
    run(resume=parse_resume_flag("Sentiment classification with Mistral"))
