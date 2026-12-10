"""RAG justification generation, shared by all models.

For each article, retrieves similar passages from other articles about the same company
(PostgreSQL + pgvector), then asks an LLM to justify the sentiment label with that evidence.

Usage (from the project root):
    python -m finsent.justification.rag                    # all models
    python -m finsent.justification.rag --model mistral    # one or more models: llama, mistral, financellama
    python -m finsent.justification.rag --resume           # continue an interrupted run
"""
import argparse
import json

from finsent.config import (JUSTIFICATIONS_DIR, PROCESSED_DIR,
                            FINBERT_RESULTS, MISTRAL_RESULTS, FINANCE_LLAMA_RESULTS,
                            MODEL_LLAMA3, MODEL_MISTRAL, MODEL_FINANCE_LLAMA)
from finsent.llm import generate
from finsent.rag.retrieval import search_similar_passages
from finsent.utils.checkpoint import RESUME_HELP, done_ids, load_results, save_results
from finsent.utils.parsing import strip_markdown

# One prompt for every model, so differences in the results come from the models and not from
# their instructions. It merges the rules of the three per-model prompts used before.
PROMPT = """You are a financial analyst writing a concise justification for a sentiment classification.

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
14. Respond in plain text only, no markdown, no asterisks.

Respond in exactly this format:
Justification: [2-3 concise sentences]"""

# What differs between models: the model name and the files. The output files and keys are
# the ones the evaluation scripts and the dashboard already read.
MODEL_CONFIGS = {
    "llama": {
        "display_name": "Llama 3.1",
        "model": MODEL_LLAMA3,
        # Llama 3.1 justifies the FinBERT labels
        "input_path": FINBERT_RESULTS,
        "label_key": "finbert_label",
        "output_key": "llama_justification_rag",
        "output_path": JUSTIFICATIONS_DIR / "llama3.1_justifications_rag.json",
    },
    "mistral": {
        "display_name": "Mistral",
        "model": MODEL_MISTRAL,
        "input_path": MISTRAL_RESULTS,
        "label_key": "mistral_label",
        "output_key": "mistral_justification_rag",
        "output_path": JUSTIFICATIONS_DIR / "mistral_justifications_rag.json",
    },
    "financellama": {
        "display_name": "Finance-Llama",
        "model": MODEL_FINANCE_LLAMA,
        "input_path": FINANCE_LLAMA_RESULTS,
        "label_key": "financellama_label",
        "output_key": "financellama_justification_rag",
        "output_path": JUSTIFICATIONS_DIR / "financellama_justifications_rag.json",
    },
}


def build_evidence_block(passages):
    if not passages:
        return "No additional evidence found."
    return "\n".join(f"- Evidence {i+1}: {p['chunk_text']}" for i, p in enumerate(passages))


def build_prompt(text, label, passages):
    return PROMPT.format(label=label, text=text, evidence=build_evidence_block(passages))


def _clean(answer):
    # Some models still add bold or bullet markers despite rule 14, or repeat the "Justification:" prefix
    return strip_markdown(answer).replace("Justification:", "").strip()


def generate_rag_justification(config, text, label, target_company, article_id=None):
    passages = search_similar_passages(text, target_company=target_company, k=5, exclude_article_id=article_id)
    prompt = build_prompt(text, label, passages)
    answer = _clean(generate(prompt, model=config["model"]))
    if not answer:
        # With temperature 0 the same prompt gives the same empty answer: ask again, differently
        answer = _clean(generate(f"{prompt}\n\nWrite the justification now, in 2-3 sentences.", model=config["model"]))
    return answer, passages


def run(model_key, input_path=None, output_path=None, resume=False):
    config = MODEL_CONFIGS[model_key]
    input_path = input_path or config["input_path"]
    output_path = output_path or config["output_path"]
    label_key = config["label_key"]

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)
    text_by_id = {a["article_id"]: f"{a['title']} {a['text']}" for a in articles}

    results = load_results(output_path, resume)
    done = done_ids(results)
    print(f"Generating RAG justifications for {len(data)} articles ({config['display_name']})...")

    for i, article in enumerate(data):
        if article["article_id"] in done:
            continue
        text = text_by_id.get(article["article_id"], article["title"])
        answer, passages = generate_rag_justification(
            config, text, article[label_key], article["entreprise_cible"], article["article_id"])

        results.append({
            "article_id": article["article_id"],
            "title": article["title"],
            "source_name": article["source_name"],
            "entreprise_cible": article["entreprise_cible"],
            label_key: article[label_key],
            config["output_key"]: answer,
            "evidence_used": [p["chunk_text"] for p in passages],
            "text": text
        })

        save_results(results, output_path)
        print(f"  [{i + 1}/{len(data)}] {article['entreprise_cible']}")

    save_results(results, output_path)
    print(f"\nDone! Saved to {output_path}")
    return results


def run_all(resume=False):
    for model_key in MODEL_CONFIGS:
        run(model_key, resume=resume)


def main():
    parser = argparse.ArgumentParser(description="Generate RAG justifications for one or more models")
    parser.add_argument("--model", nargs="+", choices=list(MODEL_CONFIGS), default=list(MODEL_CONFIGS),
                        help="models to run (default: all)")
    parser.add_argument("--resume", action="store_true",
                        help=RESUME_HELP)
    args = parser.parse_args()
    for model_key in args.model:
        run(model_key, resume=args.resume)


if __name__ == "__main__":
    main()
