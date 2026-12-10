"""Information extraction: one structured LLM call per article returns the companies it mentions
(with their role and the news' sentiment for each), the events and the risks, each backed by a
quote from the article.

The answer must follow the schema in extraction/schema.py. The code then links each company to the
reference table (ticker, sector) and checks that every quote really appears in the article, so
invented evidence is flagged instead of trusted.

Usage (from the project root):
    python -m finsent.extraction.entities            # all articles
    python -m finsent.extraction.entities --resume   # continue an interrupted run
"""
import json
import re
from typing import get_args

from pydantic import ValidationError

from finsent.config import ENTITIES_RESULTS, LLM_PROVIDER, MODEL_EXTRACTION, PROCESSED_DIR
from finsent.extraction.schema import ArticleExtraction, CompanyRole, EventType, RiskType, inline_json_schema
from finsent.llm import generate
from finsent.reference import company_info, find_company, is_named_in, mentions_company, normalize_name
from finsent.utils.checkpoint import done_ids, load_results, parse_resume_flag, save_results
from finsent.utils.text import comparable

JSON_SCHEMA = inline_json_schema(ArticleExtraction)

# A second attempt, told what was wrong, fixes most invalid answers
MAX_ATTEMPTS = 2

# A quote shorter than this proves nothing ("Apple" is in every Apple article)
MIN_EVIDENCE_WORDS = 3

# Models often skip a few words when copying a quote ("Viking Fund Management [LLC] increased"). A quote
# still counts if at most this many article words are skipped; every word the model writes must be in the
# article, in the same order, so a changed word or number ("rise" for "fall", "15%" for "12%") never passes.
MAX_SKIPPED_WORDS = 3

PROMPT_TEMPLATE = """You are a financial analyst extracting structured information from a news article for investors.
The article was collected for this company: {target}

Return a JSON object with three lists:
- "companies": every company the article names. For each one: its name as written in the article, its role ({roles}), the sentiment of this news for that company's investors (positive, negative or neutral), a one-sentence justification, and evidence.
- "events": what happened, each with a type from: {event_types}.
- "risks": risks the article explicitly states, each with a type from: {risk_types}. Use an empty list if the article states no risk. Do not add generic risks the article does not mention.

Rules:
- Every "evidence" must be an exact quote of 5 to 25 words, copied character for character from the article: do not summarize, reword, shorten or add anything.
- Write each company name as it appears in the article, without its ticker or stock exchange.
- Only extract what the article says. Do not use outside knowledge.
- A fund or firm that buys or sells a company's shares has the role "investor"; the company whose shares are traded is the "subject".
- Keep descriptions short: at most 12 words.

Article:
{text}"""


def build_prompt(text, target):
    return PROMPT_TEMPLATE.format(
        target=target,
        roles=", ".join(get_args(CompanyRole)),
        event_types=", ".join(get_args(EventType)),
        risk_types=", ".join(get_args(RiskType)),
        text=text,
    )


def article_text(article):
    # A few articles have no body text, only a title
    return f"{article['title']}\n{article.get('text') or ''}".strip()


def _found_in(piece, source):
    """True if the piece's words appear in the source in order, with at most MAX_SKIPPED_WORDS source
    words skipped between them."""
    if f" {piece} " in f" {source} ":
        return True
    words, source_words = piece.split(), source.split()
    for start, word in enumerate(source_words):
        if word != words[0]:
            continue
        position, skipped = start, 0
        for next_word in words[1:]:
            position += 1
            while position < len(source_words) and source_words[position] != next_word and skipped <= MAX_SKIPPED_WORDS:
                position += 1
                skipped += 1
            if position >= len(source_words) or skipped > MAX_SKIPPED_WORDS:
                break
        else:
            return True
    return False


def is_quoted(evidence, text):
    """True if the evidence is copied from the text (see _found_in). Case, punctuation and quote marks
    are ignored. A quote shortened with '...' must match piece by piece."""
    pieces = [comparable(p) for p in re.split(r"\.\.\.|…", evidence or "")]
    pieces = [p for p in pieces if p]
    if not pieces or sum(len(p.split()) for p in pieces) < MIN_EVIDENCE_WORDS:
        return False
    source = comparable(text)
    return all(_found_in(p, source) for p in pieces)


def _strip_code_fence(answer):
    # Some models wrap JSON in ```json ... ``` even in JSON mode
    match = re.match(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", answer, re.DOTALL)
    return match.group(1) if match else answer


def _describe(error):
    """A short, readable summary of a validation error, sent back to the model on retry."""
    parts = [f"{'.'.join(str(x) for x in e['loc']) or 'answer'}: {e['msg']}" for e in error.errors()[:3]]
    return "; ".join(parts)


def enrich(extraction, text):
    """Links companies to the reference table, removes duplicate companies and companies the article
    never names, and checks every quote.

    A model told which company the article was collected for sometimes lists it even when the article
    is about another company; its quote can still be real text from the article, so the name itself
    must be found in the article."""
    companies, seen = [], set()
    for mention in extraction.companies:
        reference = find_company(mention.name)
        key = reference["name"] if reference else normalize_name(mention.name)
        named = mentions_company(reference, text) if reference else is_named_in(mention.name, text)
        if key in seen or not named:
            continue
        seen.add(key)
        companies.append({
            **mention.model_dump(),
            "linked_company": reference["name"] if reference else None,
            "ticker": reference["ticker"] if reference else None,
            "sector": reference["sector"] if reference else None,
            "evidence_verified": is_quoted(mention.evidence, text),
        })

    def checked(items):
        return [{**item.model_dump(), "evidence_verified": is_quoted(item.evidence, text)} for item in items]

    return {"companies": companies, "events": checked(extraction.events), "risks": checked(extraction.risks)}


def extract_article(article, model=None):
    """Returns (extraction, error): the extracted lists, or None and the reason after MAX_ATTEMPTS invalid answers."""
    model = model or MODEL_EXTRACTION
    text = article_text(article)
    base_prompt = build_prompt(text, article["entreprise_cible"])
    prompt, error = base_prompt, None

    for _ in range(MAX_ATTEMPTS):
        answer = generate(prompt, model=model, json_schema=JSON_SCHEMA)
        try:
            extraction = ArticleExtraction.model_validate_json(_strip_code_fence(answer))
            return enrich(extraction, text), None
        except ValidationError as validation_error:
            error = _describe(validation_error)
            prompt = (f"{base_prompt}\n\nYour previous answer was not valid ({error}). "
                      f"Answer again with the JSON object only.")
    return None, error


def build_record(article, extraction, error, model):
    target = article["entreprise_cible"]
    info = company_info(target)
    extraction = extraction or {"companies": [], "events": [], "risks": []}
    target_mention = next((c for c in extraction["companies"] if c["linked_company"] == target), None)
    return {
        "article_id": article["article_id"],
        "title": article["title"],
        "source_name": article["source_name"],
        "entreprise_cible": target,
        "ticker": info["ticker"] if info else None,
        "sector": info["sector"] if info else None,
        # The news' sentiment for the company the article was collected for, if the model found it
        "target_sentiment": target_mention["sentiment"] if target_mention else None,
        **extraction,
        "provider": LLM_PROVIDER,
        "model": model,
        "error": error,
    }


def print_summary(results):
    items = [i for r in results for key in ("companies", "events", "risks") for i in r[key]]
    verified = sum(i["evidence_verified"] for i in items)
    failed = sum(1 for r in results if r["error"])
    with_target = sum(1 for r in results if r["target_sentiment"])
    print(f"\nArticles: {len(results)}  |  failed: {failed}  |  target company found: {with_target}")
    if items:
        print(f"Evidence quotes found in the article: {verified}/{len(items)} ({verified / len(items):.0%})")


def run(output_path=None, resume=False, model=None):
    model = model or MODEL_EXTRACTION
    output_path = output_path or ENTITIES_RESULTS
    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    results = load_results(output_path, resume)
    done = done_ids(results)
    print(f"Extracting information from {len(articles)} articles with {model} ({LLM_PROVIDER})...")

    for i, article in enumerate(articles):
        if article["article_id"] in done:
            continue
        extraction, error = extract_article(article, model)
        results.append(build_record(article, extraction, error, model))
        save_results(results, output_path)

        record = results[-1]
        status = f"error: {error}" if error else (
            f"{len(record['companies'])} companies, {len(record['events'])} events, {len(record['risks'])} risks")
        print(f"  [{i + 1}/{len(articles)}] {article['entreprise_cible']} -> {status}")

    save_results(results, output_path)
    print_summary(results)
    print(f"Saved to {output_path}")
    return results


if __name__ == "__main__":
    run(resume=parse_resume_flag("Information extraction: companies, sentiment per company, events and risks"))
