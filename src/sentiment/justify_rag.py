"""RAG justification generation, shared by all models.

For each article, retrieves similar passages from other articles about the same company
(PostgreSQL + pgvector), then asks an LLM to justify the sentiment label with that evidence.

Usage (from the project root):
    python src/sentiment/justify_rag.py                     # all models
    python src/sentiment/justify_rag.py --model mistral     # one or more models: llama, mistral, financellama
"""
import argparse
import json
import sys
from pathlib import Path
import ollama

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (SENTIMENTS_DIR, JUSTIFICATIONS_DIR, PROCESSED_DIR,
                    MODEL_LLAMA3, MODEL_MISTRAL, MODEL_FINANCE_LLAMA)
from rag.retrieval import search_similar_passages
from utils.text_parsing import strip_markdown

# Each model keeps the exact prompt it was evaluated with, so existing results stay comparable.
LLAMA_PROMPT = """You are a financial analyst writing a concise justification for a sentiment classification.
Sentiment classification: {label}
MAIN ARTICLE:
{text}
RETRIEVED EVIDENCE:
The following passages were retrieved using semantic similarity.
They are ordered from most similar to least similar to the main article:
{evidence}
Your task is to write a 2-3 sentence justification explaining why the given sentiment is supported by the MAIN ARTICLE.
IMPORTANT RULES:
1. The MAIN ARTICLE is the primary source and the main basis for your justification.
2. The retrieved evidence is supplementary information that can improve the justification when it is relevant.
3. Evaluate the relevance of each evidence passage before using it.
4. Use an evidence passage only if it directly supports, clarifies, or provides useful context for information in the main article.
5. You do NOT need to use every evidence passage.
6. Ignore evidence that is irrelevant, redundant, ambiguous, outdated, or contradictory to the main article.
7. Do not force information from the evidence into the justification.
8. Do not invent or infer facts that are not supported by the main article or relevant evidence.
9. Focus on concrete financial factors, events, results, trends, or indicators that explain the sentiment.
10. Do not simply repeat the sentiment label.

Respond in exactly this format:
Justification: [2-3 concise sentences]"""

FINANCE_LLAMA_PROMPT = """You are a financial analyst writing a concise justification for a sentiment classification.
Sentiment classification: {label}
MAIN ARTICLE:
{text}
RETRIEVED EVIDENCE:
The following passages were retrieved using semantic similarity.
They are ordered from most similar to least similar to the main article:
{evidence}
Your task is to write a 2-3 sentence justification explaining why the given sentiment is supported by the MAIN ARTICLE.
IMPORTANT RULES:
1. The MAIN ARTICLE is the primary source and the main basis for your justification.
2. The retrieved evidence is supplementary information that can improve the justification when it is relevant.
3. Evaluate the relevance of each evidence passage before using it.
4. Use an evidence passage only if it directly supports, clarifies, or provides useful context for information in the main article.
5. You do NOT need to use every evidence passage.
6. Ignore evidence that is irrelevant, redundant, ambiguous, outdated, or contradictory to the main article.
7. Do not invent or infer facts that are not supported by the main article or relevant evidence.
8. Focus on concrete financial factors, events, results, trends, or indicators that explain the sentiment.
9. Do not simply repeat the sentiment label.
10. Respond in plain text only, no markdown, no asterisks.

Respond in exactly this format:
Justification: [2-3 concise sentences]"""

MISTRAL_PROMPT = """You are a financial analyst writing a concise justification for a sentiment classification.

Sentiment classification: {label}

MAIN ARTICLE:
{text}

RETRIEVED EVIDENCE:
The following passages were retrieved using semantic similarity.
They are ordered from most similar to least similar to the main article:
{evidence}

Your task is to write a 2-3 sentence justification explaining why the given sentiment is supported by the MAIN ARTICLE.

IMPORTANT RULES:
1. The MAIN ARTICLE is the primary source and the main basis for your justification.
2. The retrieved evidence is supplementary information that can improve the justification when it is relevant.
3. Evaluate the relevance of each evidence passage before using it.
4. Use an evidence passage only if it directly supports, clarifies, or provides useful context for information in the main article.
5. Evidence 1 is the most semantically similar passage, but do not assume that it is automatically the most useful evidence.
6. You do NOT need to use every evidence passage.
7. Ignore evidence that is irrelevant, redundant, ambiguous, outdated, or contradictory to the main article.
8. Do not force information from the evidence into the justification.
9. Do not replace information from the main article with information from the retrieved evidence.
10. Do not invent or infer facts that are not supported by the main article or relevant evidence.
11. Focus on concrete financial factors, events, results, trends, or indicators that explain the sentiment.
12. Do not simply repeat the sentiment label.
13. The final justification must remain consistent with the information in the main article.

Before writing the justification, identify the most useful information from the main article and determine whether any retrieved evidence adds relevant supporting or contextual information.

Respond in exactly this format:
Justification: [2-3 concise sentences]"""

# Everything that differs between models. The output files and keys are the ones the
# evaluation scripts and the dashboard already read.
MODEL_CONFIGS = {
    "llama": {
        "display_name": "Llama 3.1",
        "ollama_model": MODEL_LLAMA3,
        "prompt": LLAMA_PROMPT,
        "numbered_evidence": True,
        "strip_markdown": False,
        # Llama 3.1 justifies the FinBERT labels
        "input_path": SENTIMENTS_DIR / "sentiment_finbert.json",
        "label_key": "finbert_label",
        "output_key": "llama_justification_rag",
        "output_path": JUSTIFICATIONS_DIR / "llama3.1_justifications_rag.json",
    },
    "mistral": {
        "display_name": "Mistral",
        "ollama_model": MODEL_MISTRAL,
        "prompt": MISTRAL_PROMPT,
        "numbered_evidence": False,
        "strip_markdown": False,
        "input_path": JUSTIFICATIONS_DIR / "mistral_justifications.json",
        "label_key": "mistral_label",
        "output_key": "mistral_justification_rag",
        "output_path": JUSTIFICATIONS_DIR / "mistral_justifications_rag.json",
    },
    "financellama": {
        "display_name": "Finance-Llama",
        "ollama_model": MODEL_FINANCE_LLAMA,
        "prompt": FINANCE_LLAMA_PROMPT,
        "numbered_evidence": True,
        "strip_markdown": True,
        "input_path": SENTIMENTS_DIR / "sentiment_financellama.json",
        "label_key": "financellama_label",
        "output_key": "financellama_justification_rag",
        "output_path": JUSTIFICATIONS_DIR / "financellama_justifications_rag.json",
    },
}


def build_evidence_block(passages, numbered=True):
    if not passages:
        return "No additional evidence found."
    if numbered:
        return "\n".join(f"- Evidence {i+1}: {p['chunk_text']}" for i, p in enumerate(passages))
    return "\n".join(f"- {p['chunk_text']}" for p in passages)


def build_prompt(config, text, label, passages):
    evidence = build_evidence_block(passages, numbered=config["numbered_evidence"])
    return config["prompt"].format(label=label, text=text, evidence=evidence)


def generate_rag_justification(config, text, label, target_company, article_id=None):
    passages = search_similar_passages(text, target_company=target_company, k=5, exclude_article_id=article_id)
    prompt = build_prompt(config, text, label, passages)
    answer = ollama.generate(model=config["ollama_model"], prompt=prompt)["response"]
    if config["strip_markdown"]:
        answer = strip_markdown(answer)
    return answer, passages


def save(results, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def run(model_key, input_path=None, output_path=None):
    config = MODEL_CONFIGS[model_key]
    input_path = input_path or config["input_path"]
    output_path = output_path or config["output_path"]
    label_key = config["label_key"]

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)
    text_by_id = {a["article_id"]: f"{a['title']} {a['text']}" for a in articles}

    JUSTIFICATIONS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    print(f"Generating RAG justifications for {len(data)} articles ({config['display_name']})...")

    for i, article in enumerate(data):
        text = text_by_id.get(article["article_id"], article["title"])
        answer, passages = generate_rag_justification(
            config, text, article[label_key], article["entreprise_cible"], article["article_id"])

        results.append({
            "article_id": article["article_id"],
            "title": article["title"],
            "source_name": article["source_name"],
            "entreprise_cible": article["entreprise_cible"],
            label_key: article[label_key],
            config["output_key"]: answer.replace("Justification:", "").strip(),
            "evidence_used": [p["chunk_text"] for p in passages],
            "text": text
        })

        print(f"  [{i + 1}/{len(data)}] {article['entreprise_cible']}")

        if (i + 1) % 20 == 0:
            save(results, output_path)

    save(results, output_path)
    print(f"\nDone! Saved to {output_path}")
    return results


def run_all():
    for model_key in MODEL_CONFIGS:
        run(model_key)


def main():
    parser = argparse.ArgumentParser(description="Generate RAG justifications for one or more models")
    parser.add_argument("--model", nargs="+", choices=list(MODEL_CONFIGS), default=list(MODEL_CONFIGS),
                        help="models to run (default: all)")
    args = parser.parse_args()
    for model_key in args.model:
        run(model_key)


if __name__ == "__main__":
    main()
