import json
import ollama

from finsent.config import LLM_OPTIONS, PROCESSED_DIR, FINANCE_LLAMA_RESULTS, MODEL_FINANCE_LLAMA
from finsent.utils.checkpoint import done_ids, load_results, parse_resume_flag, save_results
from finsent.utils.parsing import extract_label, extract_justification, strip_markdown


PROMPT_TEMPLATE = """Analyze the sentiment of this financial news article for investors.

Respond in this exact format, plain text only, no markdown:
Sentiment: [positive/negative/neutral]
Justification: [1-2 sentences explaining why]

Article: {text}"""

def analyze_sentiment(text):
    prompt = PROMPT_TEMPLATE.format(text=text)
    response = ollama.generate(model=MODEL_FINANCE_LLAMA, prompt=prompt, options=LLM_OPTIONS)
    return response["response"]

def run(output_path=None, resume=False):
    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    print(f"Processing {len(articles)} articles with Finance-Llama-8B...")
    output_path = output_path or FINANCE_LLAMA_RESULTS
    results = load_results(output_path, resume)
    done = done_ids(results)

    for i, article in enumerate(articles):
        if article["article_id"] in done:
            continue
        text = f"{article['title']} {article['text']}"
        answer = strip_markdown(analyze_sentiment(text))

        results.append({
            "article_id": article["article_id"],
            "title": article["title"],
            "source_name": article["source_name"],
            "entreprise_cible": article["entreprise_cible"],
            "native_sentiment_label": article.get("native_sentiment_label"),
            "native_sentiment_score": article.get("native_sentiment_score"),
            "financellama_reponse": answer,
            "financellama_label": extract_label(answer),
            "financellama_justification": extract_justification(answer),
            "text": article["text"]
        })

        save_results(results, output_path)
        print(f"  [{i + 1}/{len(articles)}] {article['entreprise_cible']} -> {results[-1]['financellama_label']}")

    save_results(results, output_path)
    print(f"\nDone! {len(results)} results saved to {output_path}")
    return results

if __name__ == "__main__":
    run(resume=parse_resume_flag("Sentiment classification with Finance-Llama"))
