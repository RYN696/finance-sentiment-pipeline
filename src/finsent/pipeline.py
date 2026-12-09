"""Pipeline orchestrator: runs the project's scripts in the right order.

Usage (from the project root):
    python -m finsent.pipeline                         # everything except collection (uses existing raw data)
    python -m finsent.pipeline --list                  # list the steps
    python -m finsent.pipeline --only benchmarks       # one or more specific steps
    python -m finsent.pipeline --from justifications   # resume from a step
    python -m finsent.pipeline --only collection       # rerun collection (external APIs)

Collection is not run by default: it calls rate-limited APIs
and overwrites the files in data/raw/.
"""
import argparse
import importlib
import sys
import time


# (name, description, run by default, [(module, function), ...])
# Modules are imported only when their step runs (avoids loading FinBERT, Ollama, etc. for nothing).
STEPS = [
    ("collection", "Article collection (Alpha Vantage, Marketaux, RSS)", False, [
        ("finsent.data_collection.collect_alphavantage", "collect"),
        ("finsent.data_collection.collect_marketaux", "collect"),
        ("finsent.data_collection.collect_rss", "collect"),
    ]),
    ("normalization", "Normalization, merging and deduplication -> articles_canonical.json", True, [
        ("finsent.preprocessing.normalize", "normalize"),
    ]),
    ("entities", "Entity extraction (Mistral)", True, [
        ("finsent.extraction.extract_entities", "run"),
    ]),
    ("sentiment", "Sentiment classification (FinBERT, Mistral, Finance-Llama)", True, [
        ("finsent.sentiment.run_finbert", "run"),
        ("finsent.sentiment.run_mistral", "run"),
        ("finsent.sentiment.run_financellama", "run"),
    ]),
    ("rag", "Vector database: table creation and population (PostgreSQL + pgvector)", True, [
        ("finsent.rag.setup_database", "create_table"),
        ("finsent.rag.populate_database", "populate"),
    ]),
    ("justifications", "Justification generation (Llama 3.1 with and without RAG; Mistral and Finance-Llama with RAG)", True, [
        ("finsent.sentiment.justify_finbert", "run"),
        ("finsent.sentiment.justify_rag", "run_all"),
    ]),
    ("evaluation", "Justification evaluation by an LLM judge (Qwen)", True, [
        ("finsent.evaluation.run_evaluate_all", "run_all"),
    ]),
    ("benchmarks", "Sentiment and justification benchmarks -> data/reports/", True, [
        ("finsent.evaluation.run_benchmark_sentiments", "run"),
        ("finsent.evaluation.run_benchmark_justifications", "run"),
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


def run_step(name, description, functions):
    print(f"\n{'=' * 70}\n>>> {name}: {description}\n{'=' * 70}")
    start = time.time()
    for module, function in functions:
        print(f"\n--- {module}.{function}()")
        getattr(importlib.import_module(module), function)()
    print(f"\n<<< {name} finished in {time.time() - start:.0f} s")


def main():
    parser = argparse.ArgumentParser(description="Financial sentiment analysis pipeline")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only", nargs="+", choices=STEP_NAMES, metavar="STEP",
                       help=f"run only these steps ({', '.join(STEP_NAMES)})")
    group.add_argument("--from", dest="start_from", choices=STEP_NAMES, metavar="STEP",
                       help="resume from this step (included)")
    group.add_argument("--list", action="store_true", help="list the steps and exit")
    args = parser.parse_args()

    if args.list:
        print_steps()
        return

    steps = select_steps(args.only, args.start_from)
    print("Planned steps: " + " -> ".join(s[0] for s in steps))

    start = time.time()
    for name, description, _, functions in steps:
        try:
            run_step(name, description, functions)
        except Exception as error:
            print(f"\nFAILED at step '{name}': {type(error).__name__}: {error}")
            print(f"After fixing it, resume with: python -m finsent.pipeline --from {name}")
            sys.exit(1)

    print(f"\nPipeline finished in {time.time() - start:.0f} s.")


if __name__ == "__main__":
    main()
