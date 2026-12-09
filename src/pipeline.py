"""Orchestrateur du pipeline : enchaîne les scripts du projet dans le bon ordre.

Utilisation (depuis la racine du projet) :
    python src/pipeline.py                         # tout, sauf la collecte (données brutes existantes)
    python src/pipeline.py --list                  # afficher les étapes
    python src/pipeline.py --only benchmarks       # une ou plusieurs étapes précises
    python src/pipeline.py --from justifications   # reprendre à partir d'une étape
    python src/pipeline.py --only collecte         # relancer la collecte (APIs externes)

La collecte n'est pas lancée par défaut : elle appelle des APIs à quota limité
et écrase les fichiers de data/raw/.
"""
import argparse
import importlib
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

# (nom, description, lancée par défaut, [(module, fonction), ...])
# Les modules sont importés seulement quand l'étape s'exécute (évite de charger FinBERT, Ollama, etc. inutilement).
ETAPES = [
    ("collecte", "Collecte des articles (Alpha Vantage, Marketaux, RSS)", False, [
        ("data_collection.collect_alphavantage", "collecter"),
        ("data_collection.collect_marketaux", "collecter"),
        ("data_collection.collect_rss", "collecter"),
    ]),
    ("normalisation", "Normalisation, fusion et déduplication -> articles_canonical.json", True, [
        ("preprocessing.normalize", "normaliser"),
    ]),
    ("entites", "Extraction d'entités (Mistral)", True, [
        ("extraction.extract_entities", "run"),
    ]),
    ("sentiment", "Classification du sentiment (FinBERT, Mistral, Finance-Llama)", True, [
        ("sentiment.run_finbert", "run"),
        ("sentiment.run_mistral", "run"),
        ("sentiment.run_financellama", "run"),
    ]),
    ("rag", "Base vectorielle : création de la table et peuplement (PostgreSQL + pgvector)", True, [
        ("rag.setup_database", "creer_table"),
        ("rag.populate_database", "peupler"),
    ]),
    ("justifications", "Génération des justifications (Llama 3.1, avec et sans RAG ; Mistral et Finance-Llama avec RAG)", True, [
        ("sentiment.justify_finbert", "run"),
        ("sentiment.justify_llama_rag", "run"),
        ("sentiment.justify_mistral_rag", "run"),
        ("sentiment.justify_financellama_rag", "run"),
    ]),
    ("evaluation", "Évaluation des justifications par LLM-juge (Qwen)", True, [
        ("evaluation.run_evaluate_all", "run_all"),
    ]),
    ("benchmarks", "Benchmarks sentiment et justifications -> data/reports/", True, [
        ("evaluation.run_benchmark_sentiments", "run"),
        ("evaluation.run_benchmark_justifications", "run"),
    ]),
]

NOMS = [e[0] for e in ETAPES]


def afficher_etapes():
    print("Étapes du pipeline :")
    for i, (nom, description, par_defaut, _) in enumerate(ETAPES, 1):
        note = "" if par_defaut else "  (seulement avec --only ou --from)"
        print(f"  {i}. {nom:<15} {description}{note}")


def selectionner(only=None, depuis=None):
    if only:
        return [e for e in ETAPES if e[0] in only]
    if depuis:
        return ETAPES[NOMS.index(depuis):]
    return [e for e in ETAPES if e[2]]


def executer_etape(nom, description, fonctions):
    print(f"\n{'=' * 70}\n>>> {nom} : {description}\n{'=' * 70}")
    debut = time.time()
    for module, fonction in fonctions:
        print(f"\n--- {module}.{fonction}()")
        getattr(importlib.import_module(module), fonction)()
    print(f"\n<<< {nom} terminé en {time.time() - debut:.0f} s")


def main():
    parser = argparse.ArgumentParser(description="Pipeline d'analyse de sentiment financier")
    groupe = parser.add_mutually_exclusive_group()
    groupe.add_argument("--only", nargs="+", choices=NOMS, metavar="ETAPE",
                        help=f"n'exécuter que ces étapes ({', '.join(NOMS)})")
    groupe.add_argument("--from", dest="depuis", choices=NOMS, metavar="ETAPE",
                        help="reprendre à partir de cette étape (incluse)")
    groupe.add_argument("--list", action="store_true", help="afficher les étapes et quitter")
    args = parser.parse_args()

    if args.list:
        afficher_etapes()
        return

    etapes = selectionner(args.only, args.depuis)
    print("Étapes prévues : " + " -> ".join(e[0] for e in etapes))

    debut = time.time()
    for nom, description, _, fonctions in etapes:
        try:
            executer_etape(nom, description, fonctions)
        except Exception as erreur:
            print(f"\nÉCHEC à l'étape '{nom}' : {type(erreur).__name__}: {erreur}")
            print(f"Après correction, reprendre avec : python src/pipeline.py --from {nom}")
            sys.exit(1)

    print(f"\nPipeline terminé en {time.time() - debut:.0f} s.")


if __name__ == "__main__":
    main()
