"""LLM-as-judge evaluation: a judge model (Qwen) scores each justification from 1 to 5 on 7 criteria.

Usage (from the project root):
    python -m finsent.evaluation.llm_judge    # evaluate every justification file listed in CONFIGS
"""
import json
import re
import ollama

from finsent.config import (LLM_OPTIONS, EVALUATION_DIR, PROCESSED_DIR, JUSTIFICATIONS_DIR, MODEL_QWEN_JUDGE,
                            FINBERT_JUSTIFICATIONS, MISTRAL_RESULTS, FINANCE_LLAMA_RESULTS)
from finsent.utils.checkpoint import done_ids, load_results, parse_resume_flag, save_results

CRITERIA = ["Faithfulness", "Relevance", "Completeness", "Clarity", "Hallucination", "Consistency", "EvidenceGrounding"]

def evaluate_justification(text, label, justification):
    prompt = f"""You are a neutral expert evaluator of financial sentiment justifications.

    Article: {text}
    Predicted sentiment: {label}
    Justification: {justification}

    Rate the justification from 1 (very poor) to 5 (excellent).

    Evaluate ONLY the quality of the justification based on the article. Apply the same standards to every justification, regardless of how it was generated.

    - Faithfulness: Is it factually accurate and free of unsupported claims?
    - Relevance: Does it focus on the most important information supporting the sentiment?
    - Completeness: Does it cover the main reasons supporting the sentiment?
    - Clarity: Is it clear, concise, and well written?
    - Hallucination: 5 = no invented or unsupported information; 1 = clearly invented information.
    - Consistency: Does it logically support the predicted sentiment?
    - EvidenceGrounding: Does it use specific facts from the article rather than vague statements?

    Respond ONLY in this format:
    Faithfulness: [score]
    Relevance: [score]
    Completeness: [score]
    Clarity: [score]
    Hallucination: [score]
    Consistency: [score]
    EvidenceGrounding: [score]"""

    response = ollama.generate(model=MODEL_QWEN_JUDGE, prompt=prompt, options=LLM_OPTIONS)
    return response["response"]

def extract_scores(answer):
    scores = {}
    for criterion in CRITERIA:
        # Accepts "Faithfulness: [4]", "**Faithfulness:** 4" and "Faithfulness: 4/5"; only scores 1 to 5
        match = re.search(rf"{criterion}\W*\s*\[?([1-5])", answer, re.IGNORECASE)
        scores[criterion] = int(match.group(1)) if match else None
    return scores

def run(justifications_path, label_key, justification_key, output_path, text_key="text", need_join=False,
        max_articles=None, resume=False):
    with open(justifications_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if max_articles:
        data = data[:max_articles]

    text_by_id = {}
    if need_join:
        with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
            articles = json.load(f)
        text_by_id = {a["article_id"]: f"{a['title']} {a['text']}" for a in articles}

    results = load_results(output_path, resume)
    done = done_ids(results)

    print(f"Evaluating {len(data)} justifications ({justifications_path.name})...")

    for i, article in enumerate(data):
        if article.get("article_id") in done:
            continue
        text = text_by_id.get(article.get("article_id")) if need_join else article.get(text_key, "")

        answer = evaluate_justification(text, article[label_key], article[justification_key])
        scores = extract_scores(answer)

        results.append({
            "article_id": article.get("article_id"),
            "title": article["title"],
            "source_name": article.get("source_name"),
            "entreprise_cible": article["entreprise_cible"],
            "label": article[label_key],
            "justification": article[justification_key],
            **{k.lower(): v for k, v in scores.items()}
        })

        save_results(results, output_path)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(data)} evaluated...")

    save_results(results, output_path)
    print(f"Done! Saved to {output_path}")
    return results


# The 6 justification methods compared in the benchmark (benchmark_justification.FILES reads
# evaluation_<name>.json). Only the first 100 articles of each are judged, to limit judge calls.
# The sentiment files do not store the full article, so their text is joined from articles_canonical.json.
CONFIGS = [
    {   # Llama 3.1 explaining the FinBERT labels, without RAG
        "name": "finbert",
        "path": FINBERT_JUSTIFICATIONS,
        "label_key": "finbert_label",
        "justification_key": "finbert_justification",
        "need_join": False
    },
    {   # Mistral's own justification, written with its sentiment label
        "name": "mistral",
        "path": MISTRAL_RESULTS,
        "label_key": "mistral_label",
        "justification_key": "mistral_justification",
        "need_join": True
    },
    {   # Finance-Llama's own justification, written with its sentiment label
        "name": "financellama",
        "path": FINANCE_LLAMA_RESULTS,
        "label_key": "financellama_label",
        "justification_key": "financellama_justification",
        "need_join": True
    },
    {
        "name": "llama_rag",
        "path": JUSTIFICATIONS_DIR / "llama3.1_justifications_rag.json",
        "label_key": "finbert_label",
        "justification_key": "llama_justification_rag",
        "need_join": False
    },
    {
        "name": "mistral_rag",
        "path": JUSTIFICATIONS_DIR / "mistral_justifications_rag.json",
        "label_key": "mistral_label",
        "justification_key": "mistral_justification_rag",
        "need_join": False
    },
    {
        "name": "financellama_rag",
        "path": JUSTIFICATIONS_DIR / "financellama_justifications_rag.json",
        "label_key": "financellama_label",
        "justification_key": "financellama_justification_rag",
        "need_join": False
    },
]


def run_all(resume=False):
    for cfg in CONFIGS:
        if not cfg["path"].exists():
            print(f"File not found, skipping: {cfg['path']}")
            continue

        output_path = EVALUATION_DIR / f"evaluation_{cfg['name']}.json"
        print(f"\n=== Evaluation: {cfg['name']} ===")
        run(
            justifications_path=cfg["path"],
            label_key=cfg["label_key"],
            justification_key=cfg["justification_key"],
            output_path=output_path,
            need_join=cfg["need_join"],
            max_articles=100,
            resume=resume
        )


if __name__ == "__main__":
    run_all(resume=parse_resume_flag("Evaluation of the justifications by an LLM judge"))
