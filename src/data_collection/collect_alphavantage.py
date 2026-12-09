import os
import json
import time
import requests
from dotenv import load_dotenv
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import RAW_DIR, ARTICLES_ALPHAVANTAGE


load_dotenv()

API_KEY = os.getenv("ALPHAVANTAGE_KEY")

# Maximum number of articles kept PER company
MAX_ARTICLES_PER_COMPANY = 20

# Pause between requests
WAIT_SECONDS = 12


COMPANIES = {
    "TotalEnergies": "TTE",
    "Sanofi": "SNY",
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Amazon": "AMZN",
    "Tesla": "TSLA",
    "Google": "GOOGL",
    "Meta": "META",
    "Nvidia": "NVDA",
    "JPMorgan": "JPM",
    "Johnson & Johnson": "JNJ"
}



# ARTICLE COLLECTION

def collect():

    if not API_KEY:
        print("ERROR: the ALPHAVANTAGE_KEY key was not found.")
        print("Check your .env file")
        return

    url = "https://www.alphavantage.co/query"

    all_articles = []

    print("STARTING COLLECTION")


    for company, ticker in COMPANIES.items():

        print(f"\nFetching articles for {company} ({ticker})...")

        params = {
            "function": "NEWS_SENTIMENT",
            "tickers": ticker,
            "limit": 50,
            "apikey": API_KEY
        }

        try:
            response = requests.get(
                url,
                params=params,
                timeout=30
            )

            response.raise_for_status()

            data = response.json()

        except requests.exceptions.RequestException as e:
            print(f"Network error for {company}: {e}")
            continue

        except ValueError:
            print(f"Error: invalid JSON response for {company}")
            continue

        if "feed" in data:

            articles = data["feed"][:MAX_ARTICLES_PER_COMPANY]

            print(
                f"{company} ({ticker}): "
                f"{len(data['feed'])} received → "
                f"{len(articles)} kept"
            )

            # Add the company name
            for article in articles:

                article["entreprise_cible"] = company
                article["ticker_cible"] = ticker

                all_articles.append(article)

        else:

            print(
                f"Error for {company}: "
                f"{data.get('Information', data.get('Note', data))}"
            )

        # Wait to respect the API rate limits
        print(f"Waiting {WAIT_SECONDS} seconds...")
        time.sleep(WAIT_SECONDS)


    RAW_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        ARTICLES_ALPHAVANTAGE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_articles,
            f,
            ensure_ascii=False,
            indent=2
        )


    print("\n" + "=" * 60)
    print("COLLECTION FINISHED")
    print("=" * 60)

    print(
        f"Total: {len(all_articles)} articles saved"
    )

    print(
        f"File: {ARTICLES_ALPHAVANTAGE}"
    )


if __name__ == "__main__":
    collect()
