import json
import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    f1_score, cohen_kappa_score, matthews_corrcoef
)

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DIR, SENTIMENTS_DIR, JUSTIFICATIONS_DIR, REPORTS_DIR
from utils.text_parsing import normalize_label


def convert_native(label, score):
    if label:
        if label in ["Bullish", "Somewhat-Bullish"]:
            return "positive"
        if label in ["Bearish", "Somewhat-Bearish"]:
            return "negative"
        return "neutral"
    if score is not None:
        if score > 0.15:
            return "positive"
        if score < -0.15:
            return "negative"
        return "neutral"
    return None


def load_native_labels():
    """Loads article_id -> converted native sentiment from articles_canonical.json"""
    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    native_by_id = {}
    for a in articles:
        native = convert_native(a.get("native_sentiment_label"), a.get("native_sentiment_score"))
        if native:
            native_by_id[a["article_id"]] = native
    return native_by_id


def compare_method(name, file_path, label_key, native_by_id):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    unusable = 0
    for article in data:
        article_id = article.get("article_id")
        native = native_by_id.get(article_id)
        # "mixed" -> "neutral", "neutraljustification" -> "neutral", "non_detecte" -> None
        predicted = normalize_label(article.get(label_key))
        if native and predicted is None:
            unusable += 1
        if native and predicted:
            rows.append({"native": native, "predicted": predicted})

    if unusable:
        print(f"\n{name}: {unusable} unusable prediction(s) skipped.")

    df = pd.DataFrame(rows)

    if len(df) == 0:
        print(f"\n{name}: no article with a native reference, skipped.")
        return None

    y_true = df["native"]
    y_pred = df["predicted"]

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)

    print(f"\n=== {name} (n={len(df)}) ===")
    print(f"Accuracy      : {accuracy:.3f}")
    print(f"Macro-F1      : {macro_f1:.3f}")
    print(f"Cohen's Kappa : {kappa:.3f}")
    print(f"MCC           : {mcc:.3f}")

    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print("\nConfusion matrix (rows=native, columns=predicted):")
    print(pd.DataFrame(cm, index=labels, columns=labels))

    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    return {
        "methode": name,
        "n_articles": len(df),
        "accuracy": round(accuracy, 3),
        "macro_f1": round(macro_f1, 3),
        "cohen_kappa": round(kappa, 3),
        "mcc": round(mcc, 3)
    }


def run():
    native_by_id = load_native_labels()
    print(f"Articles with a native reference: {len(native_by_id)}")

    configs = [
        {"name": "FinBERT", "path": SENTIMENTS_DIR / "sentiment_finbert.json", "label_key": "finbert_label"},
        {"name": "Mistral", "path": JUSTIFICATIONS_DIR / "mistral_justifications.json", "label_key": "mistral_label"},
        {"name": "Finance-Llama", "path": SENTIMENTS_DIR / "sentiment_financellama.json", "label_key": "financellama_label"},
    ]

    results = []
    for cfg in configs:
        if not cfg["path"].exists():
            print(f"File not found, skipped: {cfg['path']}")
            continue
        res = compare_method(cfg["name"], cfg["path"], cfg["label_key"], native_by_id)
        if res:
            results.append(res)

    table = pd.DataFrame(results)
    print("\n\n=== SUMMARY TABLE ===")
    print(table)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / "benchmark_sentiments.json"
    table.to_json(output_path, orient="records", indent=2)
    print(f"\nSaved to {output_path}")

    return table


if __name__ == "__main__":
    run()