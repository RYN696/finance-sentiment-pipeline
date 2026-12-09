import pytest

from finsent.reference import COMPANIES, GICS_SECTORS, company_info, find_company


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
