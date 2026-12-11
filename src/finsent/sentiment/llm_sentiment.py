"""Sentiment classification with LLMs (Mistral, Finance-Llama).

Every model gets the same prompt and must answer with the same JSON schema, so differences in the
results come from the models and not from their instructions. The labels are defined without pushing
the model towards or away from any of them.

Usage (from the project root):
    python -m finsent.sentiment.llm_sentiment                        # all models
    python -m finsent.sentiment.llm_sentiment --model financellama   # one or more models: mistral, financellama
    python -m finsent.sentiment.llm_sentiment --resume               # continue an interrupted run
"""
import argparse
import json
from typing import Literal

from pydantic import BaseModel, ValidationError

from finsent.config import FINANCE_LLAMA_RESULTS, MISTRAL_RESULTS, MODEL_FINANCE_LLAMA, MODEL_MISTRAL, PROCESSED_DIR
from finsent.extraction.schema import inline_json_schema
from finsent.llm import generate
from finsent.utils.checkpoint import RESUME_HELP, done_ids, load_results, save_results
from finsent.utils.parsing import extract_justification, extract_label, strip_code_fence, strip_markdown

PROMPT = """You are a financial analyst. Classify the sentiment of this news article for investors.

Labels:
- positive: the article reports facts that are good for investors, for example higher earnings, a contract win, an analyst upgrade or a dividend increase.
- negative: the article reports facts that are bad for investors, for example losses, an analyst downgrade, a lawsuit, job cuts or missed expectations.
- neutral: the article has no clear financial impact, or its good and bad facts balance out.

Rules:
- Judge the facts, not the tone: reassuring or alarming wording does not change the label.
- Use only the article, not outside knowledge.

Return a JSON object with "sentiment" (positive, negative or neutral) and "justification" (1-2 sentences naming the facts that decided it).

Article:
{text}"""


class SentimentAnswer(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    justification: str


JSON_SCHEMA = inline_json_schema(SentimentAnswer)

# What differs between models: the model name and the output file. The output keys are the ones the
# benchmark, the judge and the dashboard read.
MODEL_CONFIGS = {
    "mistral": {"display_name": "Mistral", "model": MODEL_MISTRAL, "output_path": MISTRAL_RESULTS},
    "financellama": {"display_name": "Finance-Llama", "model": MODEL_FINANCE_LLAMA, "output_path": FINANCE_LLAMA_RESULTS},
}


def classify(text, model):
    """Returns (raw answer, label, justification). An answer that does not follow the schema is still
    read as text, so a formatting slip does not lose the label."""
    answer = generate(PROMPT.format(text=text), model=model, json_schema=JSON_SCHEMA)
    try:
        parsed = SentimentAnswer.model_validate_json(strip_code_fence(answer))
        return answer, parsed.sentiment, parsed.justification.strip()
    except ValidationError:
        text_answer = strip_markdown(answer)
        return answer, extract_label(text_answer), extract_justification(text_answer)


def run(model_key, output_path=None, resume=False):
    config = MODEL_CONFIGS[model_key]
    output_path = output_path or config["output_path"]
    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    results = load_results(output_path, resume)
    done = done_ids(results)
    print(f"Classifying {len(articles)} articles with {config['display_name']}...")

    for i, article in enumerate(articles):
        if article["article_id"] in done:
            continue
        answer, label, justification = classify(f"{article['title']} {article['text']}", config["model"])

        results.append({
            "article_id": article["article_id"],
            "title": article["title"],
            "source_name": article["source_name"],
            "entreprise_cible": article["entreprise_cible"],
            "native_sentiment_label": article.get("native_sentiment_label"),
            "native_sentiment_score": article.get("native_sentiment_score"),
            f"{model_key}_response": answer,
            f"{model_key}_label": label,
            f"{model_key}_justification": justification,
        })

        save_results(results, output_path)
        print(f"  [{i + 1}/{len(articles)}] {article['entreprise_cible']} -> {label}")

    save_results(results, output_path)
    print(f"\nDone! {len(results)} results saved to {output_path}")
    return results


def run_all(resume=False):
    for model_key in MODEL_CONFIGS:
        run(model_key, resume=resume)


def main():
    parser = argparse.ArgumentParser(description="Sentiment classification with LLMs, one shared prompt")
    parser.add_argument("--model", nargs="+", choices=list(MODEL_CONFIGS), default=list(MODEL_CONFIGS),
                        help="models to run (default: all)")
    parser.add_argument("--resume", action="store_true", help=RESUME_HELP)
    args = parser.parse_args()
    for model_key in args.model:
        run(model_key, resume=args.resume)


if __name__ == "__main__":
    main()
