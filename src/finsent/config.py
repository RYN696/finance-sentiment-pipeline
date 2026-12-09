from pathlib import Path
import os
from dotenv import load_dotenv
load_dotenv()

# Project root
ROOT_DIR = Path(__file__).resolve().parents[2]  # this file is src/finsent/config.py

# Data folders
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

SENTIMENTS_DIR = DATA_DIR / "sentiments"
JUSTIFICATIONS_DIR = DATA_DIR / "justifications"
EVALUATION_DIR = DATA_DIR / "evaluation"
REPORTS_DIR = DATA_DIR / "reports"
ENTITIES_DIR = DATA_DIR / "entities"
FIGURES_DIR = DATA_DIR / "figures"
COMPANIES_DIR = DATA_DIR / "companies"

# Raw / prepared files
ARTICLES_ALPHAVANTAGE = RAW_DIR / "articles_alphavantage.json"

# Sentiment results
FINBERT_RESULTS = SENTIMENTS_DIR / "sentiment_finbert.json"
MISTRAL_RAG_RESULTS = SENTIMENTS_DIR / "sentiment_mistral_rag.json"

# Justifications and evaluation
FINBERT_JUSTIFICATIONS = JUSTIFICATIONS_DIR / "finbert_justifications.json"
EVALUATION_JUSTIFICATIONS = EVALUATION_DIR / "evaluation_justifications_finbert.json"
EVALUATION_JUSTIFICATIONS_RAG = EVALUATION_DIR / "evaluation_justifications_rag.json"
MISTRAL_RESULTS = JUSTIFICATIONS_DIR / "mistral_justifications.json"



# Comparison reports
COMPARISON_3_METHODS = REPORTS_DIR / "comparaison_3_methodes.json"
COMPARISON_RAG_API = REPORTS_DIR / "comparaison_mistral_rag_api.json"


# Models used
MODEL_MISTRAL = "mistral"
MODEL_QWEN_JUDGE = "qwen2.5:7b"
MODEL_EMBEDDINGS = "BAAI/bge-base-en-v1.5"
MODEL_FINANCE_LLAMA = "martain7r/finance-llama-8b:q4_k_m"
MODEL_LLAMA3 = "llama3.1:8b"


POSTGRES_CONFIG = {
    "host": os.getenv("POSTGRES_HOST"),
    "port": os.getenv("POSTGRES_PORT"),
    "dbname": os.getenv("POSTGRES_DB"),
    "user": os.getenv("POSTGRES_USER"),
    "password": os.getenv("POSTGRES_PASSWORD"),
}
