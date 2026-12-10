import os
import json
import time
import requests
from dotenv import load_dotenv

from finsent.config import RAW_DIR

load_dotenv()
API_KEY = os.getenv("MARKETAUX_KEY")

COMPANIES = {
    "TotalEnergies": "TTE", "LVMH": "MC", "Sanofi": "SNY",
    "Air Liquide": "AI", "Schneider Electric": "SU", "BNP Paribas": "BNP",
    "AXA": "CS", "Danone": "BN", "Airbus": "AIR",
    "Apple": "AAPL", "Microsoft": "MSFT", "Amazon": "AMZN",
    "Tesla": "TSLA", "Google": "GOOGL", "Meta": "META",
    "Nvidia": "NVDA", "JPMorgan": "JPM", "Johnson & Johnson": "JNJ",
    "Walmart": "WMT", "Visa": "V", "ExxonMobil": "XOM",
    "Coca-Cola": "KO", "Netflix": "NFLX", "Disney": "DIS", "Intel": "INTC"
}

def collect():
    if not API_KEY:
        print("ERROR: the MARKETAUX_KEY key was not found. Check your .env file")
        return []

    url = "https://api.marketaux.com/v1/news/all"

    output_path = RAW_DIR / "articles_marketaux.json"
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            all_articles = json.load(f)
    else:
        all_articles = []

    existing_urls = {a["url"] for a in all_articles}  # avoids duplicates

    for company, symbol in COMPANIES.items():
        params = {
            "symbols": symbol,
            "filter_entities": "true",
            "language": "en",
            "limit": 50,
            "api_token": API_KEY
        }

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as e:
            print(f"Network error for {company}: {e}")
            continue
        except ValueError:
            print(f"Error: invalid JSON response for {company}")
            continue

        if "data" in data:
            print(f"{company} ({symbol}): {len(data['data'])} articles fetched")
            for article in data["data"]:
                if article["url"] in existing_urls:
                    continue  # already present, skip

                entity = next((e for e in article["entities"] if e["symbol"] == symbol), None)
                all_articles.append({
                    "entreprise_cible": company,
                    "title": article["title"],
                    "summary": article["description"],
                    "source": article["source"],
                    "url": article["url"],
                    "published_at": article["published_at"],
                    "match_score": entity["match_score"] if entity else None,
                    "marketaux_sentiment": entity["sentiment_score"] if entity else None
                })
                existing_urls.add(article["url"])
        else:
            print(f"Error for {company}:", data)

        time.sleep(1)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_articles, f, ensure_ascii=False, indent=2)

    print(f"\nCumulative total: {len(all_articles)} articles saved to {output_path}")
    return all_articles

if __name__ == "__main__":
    collect()
