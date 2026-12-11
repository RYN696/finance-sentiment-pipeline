"""Justification generation, with and without RAG, shared by all models.

Each model explains a sentiment label in 2-3 sentences. With RAG, passages from other articles about
the same company are retrieved (PostgreSQL + pgvector) and added to the prompt as evidence; without
RAG, the evidence block is empty. The prompt is otherwise identical for every model and both modes,
so the benchmark compares one thing at a time: the model, or the evidence.

Usage (from the project root):
    python -m finsent.justification.justify                       # all models, with and without RAG
    python -m finsent.justification.justify --model mistral       # one or more models: llama, mistral, financellama
    python -m finsent.justification.justify --mode rag            # only with RAG (or: plain)
    python -m finsent.justification.justify --resume              # continue an interrupted run
"""
import argparse
import json

from finsent.config import (FINANCE_LLAMA_RESULTS, FINBERT_RESULTS, JUSTIFICATIONS_DIR, MISTRAL_RESULTS,
                            MODEL_FINANCE_LLAMA, MODEL_LLAMA3, MODEL_MISTRAL, PROCESSED_DIR)
from finsent.llm import generate
from finsent.utils.checkpoint import RESUME_HELP, done_ids, load_results, save_results
from finsent.utils.parsing import strip_markdown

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

NO_EVIDENCE = "No additional evidence found."

MODES = ("plain", "rag")

# Each model justifies the labels of one sentiment method: Llama 3.1 has no sentiment step of its own,
# so it explains the FinBERT labels; Mistral and Finance-Llama explain their own labels.
MODEL_CONFIGS = {
    "llama": {"display_name": "Llama 3.1", "model": MODEL_LLAMA3,
              "input_path": FINBERT_RESULTS, "label_key": "finbert_label"},
    "mistral": {"display_name": "Mistral", "model": MODEL_MISTRAL,
                "input_path": MISTRAL_RESULTS, "label_key": "mistral_label"},
    "financellama": {"display_name": "Finance-Llama", "model": MODEL_FINANCE_LLAMA,
                     "input_path": FINANCE_LLAMA_RESULTS, "label_key": "financellama_label"},
}


def suffix(mode):
    return "_rag" if mode == "rag" else ""


def output_path(model_key, mode):
    """data/justifications/<model>_justifications[_rag].json"""
    return JUSTIFICATIONS_DIR / f"{model_key}_justifications{suffix(mode)}.json"


def output_key(model_key, mode):
    """<model>_justification[_rag]: the field holding the justification in the output file."""
    return f"{model_key}_justification{suffix(mode)}"


def build_evidence_block(passages):
    if not passages:
        return NO_EVIDENCE
    return "\n".join(f"- Evidence {i+1}: {p['chunk_text']}" for i, p in enumerate(passages))


def build_prompt(text, label, passages):
    return PROMPT.format(label=label, text=text, evidence=build_evidence_block(passages))


def _clean(answer):
    # Some models still add bold or bullet markers despite rule 14, or repeat the "Justification:" prefix
    return strip_markdown(answer).replace("Justification:", "").strip()


def retrieve(text, target_company, article_id):
    # Imported here so the plain mode needs neither the database nor the embedding model
    from finsent.rag.retrieval import search_similar_passages
    return search_similar_passages(text, target_company=target_company, k=5, exclude_article_id=article_id)


def justify(config, text, label, passages):
    """Returns the justification of a label, written with the given evidence passages (none in plain mode)."""
    prompt = build_prompt(text, label, passages)
    answer = _clean(generate(prompt, model=config["model"]))
    if not answer:
        # With temperature 0 the same prompt gives the same empty answer: ask again, differently
        answer = _clean(generate(f"{prompt}\n\nWrite the justification now, in 2-3 sentences.", model=config["model"]))
    return answer


def run(model_key, mode="rag", output=None, resume=False):
    config = MODEL_CONFIGS[model_key]
    output = output or output_path(model_key, mode)
    label_key = config["label_key"]

    with open(config["input_path"], "r", encoding="utf-8") as f:
        data = json.load(f)
    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)
    text_by_id = {a["article_id"]: f"{a['title']} {a['text']}" for a in articles}

    results = load_results(output, resume)
    done = done_ids(results)
    print(f"Generating justifications for {len(data)} articles ({config['display_name']}, {mode})...")

    for i, article in enumerate(data):
        if article["article_id"] in done:
            continue
        text = text_by_id.get(article["article_id"], article["title"])
        passages = retrieve(text, article["entreprise_cible"], article["article_id"]) if mode == "rag" else []
        justification = justify(config, text, article[label_key], passages)

        results.append({
            "article_id": article["article_id"],
            "title": article["title"],
            "source_name": article["source_name"],
            "entreprise_cible": article["entreprise_cible"],
            label_key: article[label_key],
            output_key(model_key, mode): justification,
            "evidence_used": [p["chunk_text"] for p in passages],
            "text": text,
        })

        save_results(results, output)
        print(f"  [{i + 1}/{len(data)}] {article['entreprise_cible']}")

    save_results(results, output)
    print(f"\nDone! Saved to {output}")
    return results


def run_all(resume=False):
    for model_key in MODEL_CONFIGS:
        for mode in MODES:
            run(model_key, mode, resume=resume)


def main():
    parser = argparse.ArgumentParser(description="Generate justifications with and without RAG")
    parser.add_argument("--model", nargs="+", choices=list(MODEL_CONFIGS), default=list(MODEL_CONFIGS),
                        help="models to run (default: all)")
    parser.add_argument("--mode", nargs="+", choices=MODES, default=list(MODES),
                        help="plain (no evidence), rag (retrieved evidence), or both (default)")
    parser.add_argument("--resume", action="store_true", help=RESUME_HELP)
    args = parser.parse_args()
    for model_key in args.model:
        for mode in args.mode:
            run(model_key, mode, resume=args.resume)


if __name__ == "__main__":
    main()
