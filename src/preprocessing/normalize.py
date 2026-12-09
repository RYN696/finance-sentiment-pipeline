import json
import hashlib
import sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import RAW_DIR, PROCESSED_DIR, MODEL_EMBEDDINGS

def make_id(url, title, source_name):
    base = url if url else f"{source_name}_{title}"
    return hashlib.md5(base.encode("utf-8")).hexdigest()

def normalize_alphavantage(article):
    return {
        "article_id": make_id(article.get("url"), article["title"], "alphavantage"),
        "title": article["title"],
        "text": article.get("summary", ""),
        "source_name": "alphavantage",
        "entreprise_cible": article["entreprise_cible"],
        "published_at": article.get("time_published", ""),
        "url": article.get("url"),
        "native_sentiment_score": article.get("overall_sentiment_score"),
        "native_sentiment_label": article.get("overall_sentiment_label"),
        "metadata": {"topics": article.get("topics", [])}
    }

def normalize_marketaux(article):
    return {
        "article_id": make_id(article.get("url"), article["title"], "marketaux"),
        "title": article["title"],
        "text": article.get("summary", ""),
        "source_name": "marketaux",
        "entreprise_cible": article["entreprise_cible"],
        "published_at": article.get("published_at", ""),
        "url": article.get("url"),
        "native_sentiment_score": article.get("marketaux_sentiment"),
        "native_sentiment_label": None,
        "metadata": {"match_score": article.get("match_score")}
    }

def normalize_rss(article):
    return {
        "article_id": make_id(article.get("url"), article["title"], "rss"),
        "title": article["title"],
        "text": article.get("summary", ""),
        "source_name": "rss",
        "entreprise_cible": article["entreprise_cible"],
        "published_at": article.get("published_at", ""),
        "url": article.get("url"),
        "native_sentiment_score": None,
        "native_sentiment_label": None,
        "metadata": {}
    }

def merge_exact_duplicates(all_articles):
    """Groups articles sharing the same article_id (exact copies), keeping track of ALL their original sources."""
    by_id = {}
    for a in all_articles:
        if a["article_id"] not in by_id:
            a["exact_duplicate_sources"] = [a["source_name"]]
            by_id[a["article_id"]] = a
        else:
            existing = by_id[a["article_id"]]
            if a["source_name"] not in existing["exact_duplicate_sources"]:
                existing["exact_duplicate_sources"].append(a["source_name"])
    return list(by_id.values())

def mark_cross_source_confirmation(articles, threshold=0.75):
    """Detects DIFFERENT articles (different texts) that cover the same topic, using semantic similarity."""
    print("Computing cross-source confirmation...")
    model = SentenceTransformer(MODEL_EMBEDDINGS)

    by_company = defaultdict(list)
    for a in articles:
        by_company[a["entreprise_cible"]].append(a)

    for company, group in by_company.items():
        if len(group) < 2:
            for a in group:
                a["similar_sources"] = [a["source_name"]]
            continue

        texts = [f"{a['title']} {a['text']}" for a in group]
        embeddings = model.encode(texts, show_progress_bar=False)

        for i, a in enumerate(group):
            confirming_sources = {a["source_name"]}
            for j, b in enumerate(group):
                if i == j or a["source_name"] == b["source_name"]:
                    continue
                sim = np.dot(embeddings[i], embeddings[j]) / (
                    np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])
                )
                if sim >= threshold:
                    confirming_sources.add(b["source_name"])
            a["similar_sources"] = sorted(confirming_sources)

    return articles

def normalize():
    all_articles = []

    with open(RAW_DIR / "articles_alphavantage.json", "r", encoding="utf-8") as f:
        for a in json.load(f):
            all_articles.append(normalize_alphavantage(a))

    with open(RAW_DIR / "articles_marketaux.json", "r", encoding="utf-8") as f:
        for a in json.load(f):
            all_articles.append(normalize_marketaux(a))

    rss_path = RAW_DIR / "articles_rss.json"
    if rss_path.exists():
        with open(rss_path, "r", encoding="utf-8") as f:
            for a in json.load(f):
                all_articles.append(normalize_rss(a))

    print(f"Total before merging exact duplicates: {len(all_articles)}")
    unique_articles = merge_exact_duplicates(all_articles)
    print(f"Total after merging: {len(unique_articles)}")
    print("\nBreakdown by source (original source kept):")
    print(Counter(a["source_name"] for a in unique_articles))

    unique_articles = mark_cross_source_confirmation(unique_articles)

    # Final merge: a source "confirms" an article if it has an exact copy OR a similar article
    for a in unique_articles:
        all_sources = set(a["exact_duplicate_sources"]) | set(a["similar_sources"])
        a["confirmed_by_sources"] = sorted(all_sources)
        del a["exact_duplicate_sources"]
        del a["similar_sources"]

    confirmed_count = sum(1 for a in unique_articles if len(a["confirmed_by_sources"]) > 1)
    print(f"\nArticles confirmed by several sources (exact copy or similar): {confirmed_count} / {len(unique_articles)}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DIR / "articles_canonical.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(unique_articles, f, ensure_ascii=False, indent=2)

    print(f"\nSaved to {output_path}")
    return unique_articles

if __name__ == "__main__":
    normalize()
