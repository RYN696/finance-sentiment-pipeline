"""Project-wide settings: data paths, model names and database connection."""
from pathlib import Path
import os
from dotenv import load_dotenv
load_dotenv()

# Project root
ROOT_DIR = Path(__file__).resolve().parents[2]  # this file is src/finsent/config.py

# Data folders, in pipeline order
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ENTITIES_DIR = DATA_DIR / "entities"
SENTIMENTS_DIR = DATA_DIR / "sentiments"
JUSTIFICATIONS_DIR = DATA_DIR / "justifications"
EVALUATION_DIR = DATA_DIR / "evaluation"
REPORTS_DIR = DATA_DIR / "reports"

# Raw files
ARTICLES_ALPHAVANTAGE = RAW_DIR / "articles_alphavantage.json"

# Sentiment results (one file per model; the LLM files also hold each model's own justification)
FINBERT_RESULTS = SENTIMENTS_DIR / "sentiment_finbert.json"
MISTRAL_RESULTS = SENTIMENTS_DIR / "sentiment_mistral.json"
FINANCE_LLAMA_RESULTS = SENTIMENTS_DIR / "sentiment_financellama.json"

# Justifications
FINBERT_JUSTIFICATIONS = JUSTIFICATIONS_DIR / "finbert_justifications.json"

# Models used
MODEL_MISTRAL = "mistral"
MODEL_QWEN_JUDGE = "qwen2.5:7b"
MODEL_EMBEDDINGS = "BAAI/bge-base-en-v1.5"
MODEL_FINANCE_LLAMA = "martain7r/finance-llama-8b:q4_k_m"
MODEL_LLAMA3 = "llama3.1:8b"

# Generation options for every Ollama call: temperature 0 makes the model pick the most likely
# token each time, so the same prompt gives the same answer and the results can be reproduced.
LLM_OPTIONS = {"temperature": 0, "seed": 42}


POSTGRES_CONFIG = {
    "host": os.getenv("POSTGRES_HOST"),
    "port": os.getenv("POSTGRES_PORT"),
    "dbname": os.getenv("POSTGRES_DB"),
    "user": os.getenv("POSTGRES_USER"),
    "password": os.getenv("POSTGRES_PASSWORD"),
}
