import pytest

from finsent.reference import COMPANIES, GICS_SECTORS, company_info, find_company, is_named_in, mentions_company


@pytest.mark.parametrize("name, expected", [
    ("Apple Inc.", "Apple"),
    ("Alphabet Inc.", "Google"),
    ("TotalEnergies SE Sponsored ADR", "TotalEnergies"),
    ("JPMorgan Chase & Co.", "JPMorgan"),
    ("Visa Inc. Class A", "Visa"),
    ("J&J", "Johnson & Johnson"),
    ("Amazon.com, Inc.", "Amazon"),
    ("The Walt Disney Company", "Disney"),
    ("LVMH Moët Hennessy Louis Vuitton SE", "LVMH"),
    ("Apple (NASDAQ: AAPL)", "Apple"),          # ticker in parentheses
    ("TotalEnergies SE (TTE)", "TotalEnergies"),
    ("NVDA", "Nvidia"),                         # the ticker alone
    ("$TSLA", "Tesla"),
])
def test_find_company_links_name_variants(name, expected):
    assert find_company(name)["name"] == expected


@pytest.mark.parametrize("name", [
    "Viking Fund Management LLC",   # an investor, not a followed company
    "Apple Hospitality REIT",       # starts like Apple but is another company
    "Meta Materials",
    "",
    None,
])
def test_find_company_rejects_other_companies(name):
    assert find_company(name) is None


def test_every_company_has_a_gics_sector_and_ticker():
    for company in COMPANIES:
        assert company["sector"] in GICS_SECTORS
        assert company["ticker"]


def test_company_info_uses_the_collected_names():
    assert company_info("Johnson & Johnson")["ticker"] == "JNJ"
    assert company_info("Unknown Corp") is None


@pytest.mark.parametrize("text, expected", [
    ("Sanofi’s vaccine was approved", True),          # curly apostrophe
    ("Shares of $SNY and SAN.PA", False),               # Sanofi's ticker is SAN.PA, not written as $SAN
    ("Plato Investment buys shares in Sanofi SA", True),
    ("Applied Materials stock opened down", False),     # not Apple
])
def test_mentions_company_by_name(text, expected):
    sanofi = company_info("Sanofi")
    assert mentions_company(sanofi, text) is expected


@pytest.mark.parametrize("text, expected", [
    ("TotalEnergies (NYSE: TTE) breaks out", True),
    ("Buys more $TTE shares", True),
    ("XOM and JNJ earn safe dividend ratings", True),   # US ticker of 3+ letters, written alone
    ("Total return of the fund", False),
])
def test_mentions_company_by_ticker(text, expected):
    company = company_info("ExxonMobil") if "XOM" in text else company_info("TotalEnergies")
    assert mentions_company(company, text) is expected


def test_mentions_company_short_tickers_need_a_ticker_marker():
    visa = company_info("Visa")  # ticker "V"
    assert not mentions_company(visa, "Shares rose V shaped")
    assert mentions_company(visa, "Payments giant (NYSE: V) rose")


def test_is_named_in():
    text = "Viking Fund Management increased its holdings."
    assert is_named_in("Viking Fund Management LLC", text)
    assert not is_named_in("Plato Investment Management", text)
    assert not is_named_in("", text)

