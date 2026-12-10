import json

import pytest

from finsent.preprocessing import normalize as norm


def article(**fields):
    base = {"title": "Sanofi wins EU approval", "text": "Sanofi said the European Commission approved its "
            "vaccine for infants, a market worth billions.", "source_name": "alphavantage",
            "entreprise_cible": "Sanofi", "url": "https://news.example.com/sanofi-approval",
            "published_at": "2026-08-18T11:40:40Z", "native_sentiment_score": 0.3,
            "native_sentiment_label": "Somewhat-Bullish", "metadata": {}}
    base.update(fields)
    base.setdefault("article_id", norm.make_id(base["url"], base["title"], base["entreprise_cible"]))
    if "article_id" not in fields:
        base["article_id"] = norm.make_id(base["url"], base["title"], base["entreprise_cible"])
    return base


@pytest.mark.parametrize("value, expected", [
    ("20260818T114040", "2026-08-18T11:40:40Z"),                # Alpha Vantage
    ("20260818T1140", "2026-08-18T11:40:00Z"),
    ("2026-07-29T16:52:09.000000Z", "2026-07-29T16:52:09Z"),    # Marketaux
    ("Wed, 12 Aug 2026 12:48:00 +0000", "2026-08-12T12:48:00Z"),  # RSS
    ("Wed, 12 Aug 2026 14:48:00 +0200", "2026-08-12T12:48:00Z"),  # converted to UTC
    ("not a date", None),
    ("", None),
    (None, None),
])
def test_parse_date(value, expected):
    assert norm.parse_date(value) == expected


def test_clean_text():
    assert norm.clean_text("  AT&amp;T\u00a0rose <b>5%</b>\n\ntoday ") == "AT&T rose 5% today"
    assert norm.clean_text(None) == ""


def test_canonical_url_ignores_tracking_parameters():
    a = norm.canonical_url("https://WWW.Zacks.com/stock/news/123/?cid=CS-ZC-FT&utm_source=x#top")
    b = norm.canonical_url("https://www.zacks.com/stock/news/123")
    assert a == b
    assert norm.canonical_url("https://site.com/a?id=7") != norm.canonical_url("https://site.com/a?id=8")


def test_make_id_is_one_per_article_and_company():
    url = "https://news.example.com/a?utm_source=rss"
    assert norm.make_id(url, "T", "Apple") == norm.make_id("https://news.example.com/a", "T", "Apple")
    assert norm.make_id(url, "T", "Apple") != norm.make_id(url, "T", "Nvidia")


@pytest.mark.parametrize("text, usable", [
    ("Sanofi said the European Commission approved its vaccine for infants.", True),
    ("", False),
    ("Click here if you are not redirected automatically to the article you requested", False),
    ("Details: cache-mrs10546-MRS 1786831963 2903414349", False),
    ("BTC$63,098.000.40%$63,098.00ETH$1,883.160.29%$1,883.16BNB$609.950.60%", False),  # price ticker
    ("Universal Technical Institute", False),                                       # too short
])
def test_has_usable_text(text, usable):
    assert norm.has_usable_text({"text": text}) is usable


@pytest.mark.parametrize("title, text, target, expected", [
    ("Sanofi’s MenQuadfi approved", "Approved for infants.", "Sanofi", True),
    ("Applied Materials stock opened down", "Chip equipment shares fell.", "Apple", False),
    ("Oracle gets new investor", "MidFirst Bank bought Oracle shares.", "Microsoft", False),
    ("Dividend ratings", "XOM and JNJ earn Very Safe ratings.", "ExxonMobil", True),
    ("BNP Paribas results", "Profit rose.", "BNP Paribas", True),   # not in the reference table
])
def test_mentions_target(title, text, target, expected):
    assert norm.mentions_target({"title": title, "text": text, "entreprise_cible": target}) is expected


def test_build_canonical_filters_and_merges():
    same_url = article(source_name="marketaux", url="https://news.example.com/sanofi-approval?utm_source=feed",
                       native_sentiment_label=None, native_sentiment_score=None)
    same_title = article(source_name="rss", url="https://other.example.com/x", native_sentiment_label=None,
                         native_sentiment_score=None, text="Sanofi said the European Commission approved its "
                         "vaccine for infants, a market worth billions of euros every year.")
    off_topic = article(title="Applied Materials opens down", text="Chip equipment shares fell sharply "
                        "after the company cut its outlook for the year.", entreprise_cible="Apple",
                        url="https://news.example.com/amat")
    empty = article(text="", url="https://news.example.com/empty", title="Sanofi update")

    canonical, removed = norm.build_canonical([article(), same_url, same_title, off_topic, empty])

    assert len(canonical) == 1
    kept = canonical[0]
    assert kept["source_name"] == "alphavantage"       # the copy with a native sentiment is kept
    assert kept["sources"] == ["alphavantage", "marketaux", "rss"]
    assert removed == {"no usable text": 1, "target company not mentioned": 1, "duplicates merged": 2}


def test_same_article_for_two_companies_is_kept_for_each():
    text = "Apple and Nvidia shares rose after strong demand for AI chips and new phones this quarter."
    apple = article(title="Apple and Nvidia rise", text=text, entreprise_cible="Apple", url="https://n.com/a")
    nvidia = article(title="Apple and Nvidia rise", text=text, entreprise_cible="Nvidia", url="https://n.com/a")
    canonical, _ = norm.build_canonical([apple, nvidia])
    assert sorted(a["entreprise_cible"] for a in canonical) == ["Apple", "Nvidia"]


def test_normalize_reads_the_three_sources(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "articles_alphavantage.json").write_text(json.dumps([{
        "title": "Tesla &amp; Einride deal", "summary": "Einride will deploy 500 Tesla electric trucks "
        "across North America over the next two years.", "url": "https://a.com/1", "entreprise_cible": "Tesla",
        "time_published": "20260818T114040", "overall_sentiment_score": 0.2,
        "overall_sentiment_label": "Somewhat-Bullish"}]), encoding="utf-8")
    (raw / "articles_rss.json").write_text(json.dumps([{
        "title": "Tesla Semi orders", "summary": "", "url": "https://b.com/2", "entreprise_cible": "Tesla",
        "published_at": "Wed, 12 Aug 2026 12:48:00 +0000"}]), encoding="utf-8")
    output = tmp_path / "processed" / "articles_canonical.json"

    canonical = norm.normalize(raw_dir=raw, output_path=output)   # marketaux file missing: skipped

    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved == canonical and len(saved) == 1                  # the RSS article has no text
    assert saved[0]["title"] == "Tesla & Einride deal"
    assert saved[0]["published_at"] == "2026-08-18T11:40:40Z"
    assert saved[0]["sources"] == ["alphavantage"]
