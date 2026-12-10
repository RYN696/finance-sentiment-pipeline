"""Reference table of the companies the project follows: ticker, GICS sector and the names used in news.

The sector is a property of the company, not of the article, so it is looked up here instead of being
asked to an LLM. The aliases link the company names an LLM extracts ("Alphabet Inc.", "TotalEnergies SE
Sponsored ADR") to one known company; unknown companies (investment funds, small firms) are kept unlinked. Tickers are the ones Yahoo Finance uses.
"""
import re

from finsent.utils.text import comparable

# The 11 sectors of the Global Industry Classification Standard (GICS)
GICS_SECTORS = (
    "Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy", "Financials",
    "Health Care", "Industrials", "Information Technology", "Materials", "Real Estate", "Utilities",
)

# "name" matches the entreprise_cible value used in the collected articles
COMPANIES = [
    {"name": "Air Liquide", "ticker": "AI.PA", "sector": "Materials", "aliases": ["air liquide"]},
    {"name": "Airbus", "ticker": "AIR.PA", "sector": "Industrials", "aliases": ["airbus"]},
    {"name": "Amazon", "ticker": "AMZN", "sector": "Consumer Discretionary", "aliases": ["amazon", "amazon com", "aws"]},
    {"name": "Apple", "ticker": "AAPL", "sector": "Information Technology", "aliases": ["apple"]},
    {"name": "AXA", "ticker": "CS.PA", "sector": "Financials", "aliases": ["axa"]},
    {"name": "Coca-Cola", "ticker": "KO", "sector": "Consumer Staples", "aliases": ["coca cola", "cocacola", "coke"]},
    {"name": "Disney", "ticker": "DIS", "sector": "Communication Services", "aliases": ["disney", "walt disney"]},
    {"name": "ExxonMobil", "ticker": "XOM", "sector": "Energy", "aliases": ["exxonmobil", "exxon mobil", "exxon"]},
    {"name": "Google", "ticker": "GOOGL", "sector": "Communication Services", "aliases": ["google", "alphabet"]},
    {"name": "Intel", "ticker": "INTC", "sector": "Information Technology", "aliases": ["intel"]},
    {"name": "Johnson & Johnson", "ticker": "JNJ", "sector": "Health Care", "aliases": ["johnson johnson", "j j", "jnj"]},
    {"name": "JPMorgan", "ticker": "JPM", "sector": "Financials", "aliases": ["jpmorgan", "jp morgan", "jpmorgan chase", "jp morgan chase"]},
    {"name": "LVMH", "ticker": "MC.PA", "sector": "Consumer Discretionary", "aliases": ["lvmh", "lvmh moet hennessy louis vuitton"]},
    {"name": "Meta", "ticker": "META", "sector": "Communication Services", "aliases": ["meta", "meta platforms", "facebook"]},
    {"name": "Microsoft", "ticker": "MSFT", "sector": "Information Technology", "aliases": ["microsoft"]},
    {"name": "Netflix", "ticker": "NFLX", "sector": "Communication Services", "aliases": ["netflix"]},
    {"name": "Nvidia", "ticker": "NVDA", "sector": "Information Technology", "aliases": ["nvidia"]},
    {"name": "Sanofi", "ticker": "SAN.PA", "sector": "Health Care", "aliases": ["sanofi"]},
    {"name": "Schneider Electric", "ticker": "SU.PA", "sector": "Industrials", "aliases": ["schneider electric", "schneider"]},
    {"name": "Tesla", "ticker": "TSLA", "sector": "Consumer Discretionary", "aliases": ["tesla"]},
    {"name": "TotalEnergies", "ticker": "TTE", "sector": "Energy", "aliases": ["totalenergies", "total energies"]},
    {"name": "Visa", "ticker": "V", "sector": "Financials", "aliases": ["visa"]},
    {"name": "Walmart", "ticker": "WMT", "sector": "Consumer Staples", "aliases": ["walmart", "wal mart"]},
]

# Words that do not identify a company: legal forms and share-class wording ("TotalEnergies SE Sponsored ADR")
_NOISE_WORDS = {"inc", "incorporated", "corp", "corporation", "co", "company", "companies", "sa", "se", "plc",
                "ltd", "limited", "llc", "ag", "nv", "the", "group", "holding", "holdings", "sponsored", "adr",
                "class", "ordinary", "shares", "stock"}

_BY_NAME = {c["name"]: c for c in COMPANIES}


def normalize_name(name):
    """'TotalEnergies SE Sponsored ADR' -> 'totalenergies', 'Visa Inc. Class A' -> 'visa',
    'Johnson & Johnson' -> 'johnson johnson', 'Apple (NASDAQ: AAPL)' -> 'apple'."""
    # A ticker in parentheses is not part of the name
    text = comparable(re.sub(r"\([^)]*\)", " ", name))
    text = re.sub(r"\bclass [a-z]\b", " ", text)
    return " ".join(w for w in text.split() if w not in _NOISE_WORDS)


def find_company(name):
    """Returns the reference entry for a company name found in an article, or None for an unknown company.
    The match is exact after normalization, so 'Apple Hospitality REIT' is not taken for Apple. A name
    written as the ticker itself ('NVDA') also matches."""
    if not name:
        return None
    normalized = normalize_name(name)
    symbol = name.strip().lstrip("$").upper()
    return next((c for c in COMPANIES if normalized in c["aliases"] or symbol == c["ticker"]), None)


def company_info(target_name):
    """Reference entry for an entreprise_cible value, or None if the company is not in the table."""
    return _BY_NAME.get(target_name)


def is_named_in(name, text):
    """True if a company name appears in the text, compared word by word after normalization:
    'Viking Fund Management LLC' is found in '... Viking Fund Management increased ...'."""
    normalized = normalize_name(name or "")
    return bool(normalized) and f" {normalized} " in f" {comparable(text)} "


def mentions_company(entry, text):
    """True if the text names a reference company: one of its aliases, or its ticker written as a ticker
    ('$TTE', 'NYSE: TTE', '(TTE)'), or alone for US tickers of 3 letters or more ('XOM and JNJ'), which
    are not ordinary words."""
    words = f" {comparable(text)} "
    if any(f" {alias} " in words for alias in entry["aliases"]):
        return True
    ticker = entry["ticker"]
    symbol = re.escape(ticker.split(".")[0])
    if re.search(rf"(\$|:\s?|\()({symbol})\b", text):
        return True
    return "." not in ticker and len(ticker) >= 3 and re.search(rf"\b{symbol}\b", text) is not None
