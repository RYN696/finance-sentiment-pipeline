"""Saving and resuming the long per-article runs (one Ollama call per article).

Results are saved after every article, so an interrupted run can continue where it stopped
instead of starting over (run with resume=True, or --resume on the command line).
"""
import argparse
import json
import os

RESUME_HELP = "keep the results already saved and continue with the remaining articles"


def parse_resume_flag(description):
    """Command line of the per-article scripts: only the --resume option."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--resume", action="store_true", help=RESUME_HELP)
    return parser.parse_args().resume


def load_results(path, resume):
    """Returns the results already saved in `path` when resuming, otherwise an empty list."""
    if not resume or not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        results = json.load(f)
    print(f"Resuming: {len(results)} article(s) already done in {path.name}")
    return results


def done_ids(results):
    return {r.get("article_id") for r in results}


def save_results(results, path):
    """Writes to a temporary file first, then swaps it in: stopping the process mid-write
    cannot leave a truncated JSON file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
