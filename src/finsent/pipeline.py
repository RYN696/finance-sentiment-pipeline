"""Pipeline orchestrator: runs the project's scripts in the right order.

Usage (from the project root):
    python -m finsent.pipeline                         # everything except collection (uses existing raw data)
    python -m finsent.pipeline --list                  # list the steps
    python -m finsent.pipeline --only benchmarks       # one or more specific steps
    python -m finsent.pipeline --from justifications   # restart from a step
    python -m finsent.pipeline --from justifications --resume   # continue an interrupted run
    python -m finsent.pipeline --only collection       # rerun collection (external APIs)

Collection is not run by default: it calls rate-limited APIs
and overwrites the files in data/raw/.

With --resume, the steps that call an LLM once per article keep the results
already saved and only process the remaining articles.
"""
import argparse
import importlib
import inspect
import sys
import time


# (name, description, run by default, [(module, function), ...])
# Modules are imported only when their step runs (avoids loading FinBERT or the embedding model for nothing).
STEPS = [
    ("collection", "Article collection (Alpha Vantage, Marketaux, RSS)", False, [
        ("finsent.collection.alphavantage", "collect"),
        ("finsent.collection.marketaux", "collect"),
        ("finsent.collection.rss", "collect"),
    ]),
    ("normalization", "Normalization, merging and deduplication -> articles_canonical.json", True, [
        ("finsent.preprocessing.normalize", "normalize"),
    ]),
    ("entities", "Information extraction: companies with role and sentiment, events, risks (structured LLM output)", True, [
        ("finsent.extraction.entities", "run"),
    ]),
    ("sentiment", "Sentiment classification (FinBERT, Mistral, Finance-Llama)", True, [
        ("finsent.sentiment.finbert", "run"),
        ("finsent.sentiment.mistral", "run"),
        ("finsent.sentiment.finance_llama", "run"),
    ]),
    ("rag", "Vector database: table creation and population (PostgreSQL + pgvector)", True, [
        ("finsent.rag.database", "build"),
    ]),
    ("justifications", "Justification generation (Llama 3.1 with and without RAG; Mistral and Finance-Llama with RAG)", True, [
        ("finsent.justification.llama", "run"),
        ("finsent.justification.rag", "run_all"),
    ]),
    ("evaluation", "Justification evaluation by an LLM judge", True, [
        ("finsent.evaluation.llm_judge", "run_all"),
    ]),
    ("benchmarks", "Sentiment and justification benchmarks -> data/reports/", True, [
        ("finsent.evaluation.benchmark_sentiment", "run"),
        ("finsent.evaluation.benchmark_justification", "run"),
    ]),
]

STEP_NAMES = [s[0] for s in STEPS]


def print_steps():
    print("Pipeline steps:")
    for i, (name, description, by_default, _) in enumerate(STEPS, 1):
        note = "" if by_default else "  (only with --only or --from)"
        print(f"  {i}. {name:<15} {description}{note}")


def select_steps(only=None, start_from=None):
    if only:
        return [s for s in STEPS if s[0] in only]
    if start_from:
        return STEPS[STEP_NAMES.index(start_from):]
    return [s for s in STEPS if s[2]]


def run_step(name, description, functions, resume=False):
    print(f"\n{'=' * 70}\n>>> {name}: {description}\n{'=' * 70}")
    start = time.time()
    for module, function in functions:
        func = getattr(importlib.import_module(module), function)
        # Only the per-article LLM steps accept resume
        kwargs = {"resume": resume} if "resume" in inspect.signature(func).parameters else {}
        print(f"\n--- {module}.{function}({'resume=True' if kwargs.get('resume') else ''})")
        func(**kwargs)
    print(f"\n<<< {name} finished in {time.time() - start:.0f} s")


def main():
    parser = argparse.ArgumentParser(description="Financial sentiment analysis pipeline")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only", nargs="+", choices=STEP_NAMES, metavar="STEP",
                       help=f"run only these steps ({', '.join(STEP_NAMES)})")
    group.add_argument("--from", dest="start_from", choices=STEP_NAMES, metavar="STEP",
                       help="start from this step (included)")
    group.add_argument("--list", action="store_true", help="list the steps and exit")
    parser.add_argument("--resume", action="store_true",
                        help="in the per-article LLM steps, keep saved results and continue with the remaining articles")
    args = parser.parse_args()

    if args.list:
        print_steps()
        return

    steps = select_steps(args.only, args.start_from)
    print("Planned steps: " + " -> ".join(s[0] for s in steps))

    start = time.time()
    for name, description, _, functions in steps:
        try:
            run_step(name, description, functions, resume=args.resume)
        except Exception as error:
            print(f"\nFAILED at step '{name}': {type(error).__name__}: {error}")
            print(f"After fixing it, continue with: python -m finsent.pipeline --from {name} --resume")
            sys.exit(1)

    print(f"\nPipeline finished in {time.time() - start:.0f} s.")


if __name__ == "__main__":
    main()
