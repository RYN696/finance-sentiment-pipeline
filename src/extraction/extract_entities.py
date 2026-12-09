import json
import sys
from pathlib import Path
import ollama

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DIR, ENTITIES_DIR, MODEL_MISTRAL
from utils.text_parsing import extract_field, clean_risks

# The field names (Entreprise, Secteur...) and "Aucun" are kept as-is: they produce the keys of the saved entity files
PROMPT_TEMPLATE = """Extract information from this financial news article. Be extremely concise — a few words per field, not sentences.

Respond in this EXACT format, nothing else:
Entreprise: [company name, 1-4 words]
Secteur: [industry sector, 1-3 words]
Evenement: [event type, 1-4 words, e.g. "Share buyback", "Earnings report", "Merger"]
Risques: [main risk in 1-5 words, or "Aucun"]

Example:
Entreprise: Apple
Secteur: Technology
Evenement: Quarterly earnings
Risques: Supply chain disruption

Article: {text}"""

def extract_entities(text):
    prompt = PROMPT_TEMPLATE.format(text=text)
    response = ollama.generate(model=MODEL_MISTRAL, prompt=prompt)
    answer = response["response"]

    return {
        "entreprise_detectee": extract_field(answer, "Entreprise"),
        "secteur": extract_field(answer, "Secteur"),
        "evenement": extract_field(answer, "Evenement"),
        "risques": clean_risks(extract_field(answer, "Risques"))
    }

def run():
    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    results = []
    # Create the folder before the loop: the checkpoint saves (every 20 articles) already write into it
    ENTITIES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Extracting entities from {len(articles)} articles...")

    for i, article in enumerate(articles):
        entities = extract_entities(f"{article['title']} {article['text']}")

        results.append({
            "article_id": article["article_id"],
            "title": article["title"],
            "source_name": article["source_name"],
            "entreprise_cible": article["entreprise_cible"],
            **entities
        })

        print(f"  [{i + 1}/{len(articles)}] {article['entreprise_cible']} -> {entities['secteur']} / {entities['evenement']}")

        if (i + 1) % 20 == 0:
            with open(ENTITIES_DIR / "entities_mistral.json", "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    output_path = ENTITIES_DIR / "entities_mistral.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone! Saved to {output_path}")
    return results

if __name__ == "__main__":
    run()
