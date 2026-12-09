import json
import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import EVALUATION_DIR, REPORTS_DIR

CRITERIA = ["faithfulness", "relevance", "completeness", "clarity", "hallucination", "consistency", "evidencegrounding"]

FILES = {
    "Llama3.1": "evaluation_finbert.json",
    "Mistral": "evaluation_mistral.json",
    "Finance-Llama": "evaluation_financellama.json",
    "Llama3.1-RAG": "evaluation_llama_rag.json",
    "Mistral-RAG": "evaluation_mistral_rag.json",
    "Finance-Llama-RAG": "evaluation_financellama_rag.json"
}

def load_evaluation(filename):
    with open(EVALUATION_DIR / filename, "r", encoding="utf-8") as f:
        df = pd.DataFrame(json.load(f))
    df.columns = [c.replace("evidence_grounding", "evidencegrounding") for c in df.columns]
    return df

def run():
    table = {}

    for method, filename in FILES.items():
        path = EVALUATION_DIR / filename
        if not path.exists():
            print(f"Missing file, skipped: {filename}")
            continue

        df = load_evaluation(filename)
        available_criteria = [c for c in CRITERIA if c in df.columns]
        mean_scores = df[available_criteria].mean().round(2)
        table[method] = mean_scores

    result = pd.DataFrame(table)
    result.loc["SCORE GLOBAL"] = result.mean().round(2)

    print("=== Justification quality benchmark ===\n")
    print(result)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / "benchmark_justifications.json"
    result.to_json(output_path, orient="index", indent=2)
    print(f"\nSaved to {output_path}")

    return result

if __name__ == "__main__":
    run()