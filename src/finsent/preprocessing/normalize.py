"""Normalization: turns the raw articles of the three sources into one clean, canonical dataset.

Every later step reads data/processed/articles_canonical.json, so this step is where the data is made
consistent once:
- one common format for the three sources (field names, sentiment fields);
- dates in ISO 8601 UTC ("2026-08-18T11:40:40Z"), whatever the source format;
- cleaned text (HTML entities, Unicode variants, extra whitespace);
- articles without usable text (empty, or a page the RSS scraper fetched instead of the article), or
  that never mention the company they were collected for, are removed;
- duplicates are merged: the same URL (tracking parameters ignored) or the same title for the same
  company. The kept copy records every source that published it.

Semantic similarity is deliberately not used to merge articles: on this data, articles written from the same
template ("X Shares Gap Up Following Analyst Upgrade") score higher than two real reports of the same
story, so it merged different news.

Usage (from the project root):
    python -m finsent.preprocessing.normalize
"""
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from finsent.config import PROCESSED_DIR, RAW_DIR
from finsent.reference import company_info, is_named_in, mentions_company
from finsent.utils.text import comparable

CANONICAL_PATH = PROCESSED_DIR / "articles_canonical.json"

# Query parameters that only track where a click came from and do not change the article
_TRACKING_PARAMS = re.compile(r"^(utm_\w+|cid|ref|os|src|source|guccounter|fbclid|gclid|mc_cid|mc_eid)$", re.I)

# A text needs at least this many words to say something about a company
MIN_TEXT_WORDS = 8

# Pages the RSS scraper sometimes fetched instead of the article: redirects and cache error pages
_SCRAPER_PAGES = re.compile(r"click here if you are not redirected|^details: cache-", re.I)


# ---------- cleaning ----------

def clean_text(text):
    """Decodes HTML entities, unifies Unicode variants (non-breaking spaces, ligatures), removes leftover
    HTML tags and collapses whitespace."""
    if not text:
        return ""
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(text.split())


def parse_date(value):
    """Returns the date as ISO 8601 UTC, or None if it cannot be read. Accepted formats:
    Alpha Vantage '20260818T114040', Marketaux '2026-07-29T16:52:09.000000Z',
    RSS 'Wed, 12 Aug 2026 12:48:00 +0000'. Alpha Vantage gives no time zone; it is read as UTC."""
    if not value:
        return None
    value = value.strip()
    # Alpha Vantage, with or without seconds. The length picks the format: strptime would read
    # "20260818T1140" with seconds as 11:04:00.
    if re.fullmatch(r"\d{8}T\d{4}(\d{2})?", value):
        date = datetime.strptime(value, "%Y%m%dT%H%M%S" if len(value) == 15 else "%Y%m%dT%H%M")
    else:
        try:
            date = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
            except (TypeError, ValueError):
                return None
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    return date.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_url(url):
    """The same article reached through different links gets the same URL: lowercase host, no
    tracking parameters, no fragment, no trailing slash."""
    if not url:
        return ""
    parts = urlsplit(url.strip())
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _TRACKING_PARAMS.match(k)]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), ""))


def make_id(url, title, target):
    """One id per (article, target company): an article collected for two companies is analysed for each."""
    base = canonical_url(url) or comparable(title)
    return hashlib.md5(f"{base}|{target}".encode("utf-8")).hexdigest()


def has_usable_text(article):
    """False for an empty text, a scraper page, or a text without enough words (a crypto price ticker
    scraped from a page header is one long 'word')."""
    text = article["text"]
    words = re.findall(r"[A-Za-z]*[a-z][A-Za-z]*", text)
    return len(words) >= MIN_TEXT_WORDS and not _SCRAPER_PAGES.search(text)


def mentions_target(article):
    """True if the title or text names the company the article was collected for (see
    reference.mentions_company). A company missing from the reference table must be named in full."""
    text = f"{article['title']} {article['text']}"
    info = company_info(article["entreprise_cible"])
    return mentions_company(info, text) if info else is_named_in(article["entreprise_cible"], text)


# ---------- one function per source ----------

def _base_record(article, source_name, text_key, date_key):
    title = clean_text(article.get("title"))
    target = article["entreprise_cible"]
    return {
        "article_id": make_id(article.get("url"), title, target),
        "title": title,
        "text": clean_text(article.get(text_key)),
        "source_name": source_name,
        "entreprise_cible": target,
        "published_at": parse_date(article.get(date_key)),
        "url": article.get("url"),
    }


def normalize_alphavantage(article):
    return {
        **_base_record(article, "alphavantage", "summary", "time_published"),
        "native_sentiment_score": article.get("overall_sentiment_score"),
        "native_sentiment_label": article.get("overall_sentiment_label"),
        "metadata": {"topics": article.get("topics", [])},
    }


def normalize_marketaux(article):
    return {
        **_base_record(article, "marketaux", "summary", "published_at"),
        "native_sentiment_score": article.get("marketaux_sentiment"),
        "native_sentiment_label": None,
        "metadata": {"match_score": article.get("match_score")},
    }


def normalize_rss(article):
    return {
        **_base_record(article, "rss", "summary", "published_at"),
        "native_sentiment_score": None,
        "native_sentiment_label": None,
        "metadata": {},
    }


SOURCES = [
    ("articles_alphavantage.json", normalize_alphavantage),
    ("articles_marketaux.json", normalize_marketaux),
    ("articles_rss.json", normalize_rss),
]


# ---------- merging ----------

def _preference(article):
    """Which copy of a duplicate to keep: one with a native sentiment (needed by the benchmark), then
    the longest text."""
    has_native = article["native_sentiment_label"] is not None or article["native_sentiment_score"] is not None
    return (has_native, len(article["text"]))


def merge_duplicates(articles):
    """Merges copies of the same article for the same company: same id (same URL) or same title.
    Keeps the preferred copy and lists every source in 'sources'."""
    groups = {}
    for article in articles:
        title_key = (article["entreprise_cible"], comparable(article["title"]))
        key = next((k for k in (article["article_id"], title_key) if k in groups), None)
        if key is None:
            groups[article["article_id"]] = [article]
            groups[title_key] = groups[article["article_id"]]
        else:
            group = groups[key]
            group.append(article)
            groups.setdefault(article["article_id"], group)
            groups.setdefault(title_key, group)

    merged, seen = [], set()
    for group in groups.values():
        if id(group) in seen:
            continue
        seen.add(id(group))
        kept = max(group, key=_preference)
        merged.append({**kept, "sources": sorted({a["source_name"] for a in group})})
    return merged


# ---------- step ----------

def load_raw(raw_dir=RAW_DIR):
    articles = []
    for filename, normalize_one in SOURCES:
        path = raw_dir / filename
        if not path.exists():
            print(f"Skipped {filename}: file not found")
            continue
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        articles.extend(normalize_one(a) for a in raw)
        print(f"{filename}: {len(raw)} articles")
    return articles


def build_canonical(articles):
    """Filters and merges normalized articles. Returns (canonical articles, counts of what was removed)."""
    removed = Counter()
    kept = []
    for article in articles:
        if not has_usable_text(article):
            removed["no usable text"] += 1
        elif not mentions_target(article):
            removed["target company not mentioned"] += 1
        else:
            kept.append(article)

    merged = merge_duplicates(kept)
    removed["duplicates merged"] = len(kept) - len(merged)
    return merged, removed


def normalize(raw_dir=RAW_DIR, output_path=CANONICAL_PATH):
    articles = load_raw(raw_dir)
    print(f"\nRaw articles: {len(articles)}")

    canonical, removed = build_canonical(articles)
    for reason, count in removed.items():
        print(f"  removed ({reason}): {count}")
    print(f"Canonical articles: {len(canonical)}")
    print(f"By source: {dict(Counter(a['source_name'] for a in canonical))}")
    print(f"Published by several sources: {sum(len(a['sources']) > 1 for a in canonical)}")
    print(f"Without a readable date: {sum(a['published_at'] is None for a in canonical)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(canonical, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {output_path}")
    return canonical


if __name__ == "__main__":
    normalize()
