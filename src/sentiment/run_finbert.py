import json
import sys
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DIR, SENTIMENTS_DIR

def load_model():
    print("Loading the FinBERT model...")
    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    model.eval()
    return tokenizer, model

def analyze_sentiment(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    scores = torch.nn.functional.softmax(outputs.logits, dim=1)[0].tolist()
    # Label order is read from the model (config.id2label) instead of being assumed
    labels = [model.config.id2label[i].lower() for i in range(len(scores))]
    result = {labels[i]: round(scores[i], 4) for i in range(len(labels))}
    final_label = labels[scores.index(max(scores))]
    return final_label, result

def run(output_path=None):
    tokenizer, model = load_model()

    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    print(f"Analyzing {len(articles)} articles with FinBERT...")
    results = []

    for i, article in enumerate(articles):
        text = f"{article['title']} {article['text']}"
        label, scores = analyze_sentiment(text, tokenizer, model)

        results.append({
            "article_id": article["article_id"],
            "title": article["title"],
            "source_name": article["source_name"],
            "entreprise_cible": article["entreprise_cible"],
            "native_sentiment_label": article.get("native_sentiment_label"),
            "native_sentiment_score": article.get("native_sentiment_score"),
            "finbert_label": label,
            "finbert_positive": scores["positive"],
            "finbert_negative": scores["negative"],
            "finbert_neutral": scores["neutral"]
        })

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(articles)} articles processed...")

    output_path = output_path or (SENTIMENTS_DIR / "sentiment_finbert.json")
    SENTIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone! Results saved to {output_path}")
    return results

if __name__ == "__main__":
    run()
