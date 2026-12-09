import feedparser
import requests
from bs4 import BeautifulSoup
import json
import time
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import RAW_DIR

FEEDS_BY_TICKER = {
    "TotalEnergies": "TTE", "LVMH": "LVMUY", "Sanofi": "SNY",
    "Apple": "AAPL", "Microsoft": "MSFT", "Amazon": "AMZN",
    "Tesla": "TSLA", "Google": "GOOGL", "Meta": "META",
    "Nvidia": "NVDA", "JPMorgan": "JPM", "Johnson & Johnson": "JNJ",
    "Walmart": "WMT", "Visa": "V", "ExxonMobil": "XOM",
    "Coca-Cola": "KO", "Netflix": "NFLX", "Disney": "DIS", "Intel": "INTC"
}

HEADERS = {"User-Agent": "Mozilla/5.0"}

def fetch_summary(url, max_chars=800):
    try:
        response = requests.get(url, headers=HEADERS, timeout=5)
        soup = BeautifulSoup(response.content, "html.parser")
        paragraphs = soup.find_all("p")
        text = " ".join(p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 40)
        return text[:max_chars]
    except Exception:
        return ""

def collect():
    all_articles = []

    for company, ticker in FEEDS_BY_TICKER.items():
        feed_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
        feed = feedparser.parse(feed_url)
        print(f"{company} ({ticker}): {len(feed.entries)} articles found in the feed")

        for entry in feed.entries[:5]:  # limit of 5 per company
            title = entry.get("title", "")
            link = entry.get("link", "")
            summary = fetch_summary(link) if link else ""

            all_articles.append({
                "entreprise_cible": company,
                "title": title,
                "summary": summary,
                "source": "Yahoo Finance RSS",
                "url": link,
                "published_at": entry.get("published", "")
            })
            time.sleep(0.3)

    print(f"\nTotal articles collected: {len(all_articles)}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RAW_DIR / "articles_rss.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_articles, f, ensure_ascii=False, indent=2)

    print(f"Saved to {output_path}")
    return all_articles

if __name__ == "__main__":
    collect()
