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

# Information extraction: companies (role, sentiment), events and risks for each article
ENTITIES_RESULTS = ENTITIES_DIR / "entities.json"

# Justifications
FINBERT_JUSTIFICATIONS = JUSTIFICATIONS_DIR / "finbert_justifications.json"

# Where the LLMs run (see finsent/llm.py): "ollama" (your machine or a Kaggle GPU), "groq" or "gemini".
# The judge can run on its own provider, e.g. generation on Ollama and judging with a larger model on Groq.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", LLM_PROVIDER)

# Model names. The defaults are Ollama names; every provider names its models differently,
# so each one can be overridden in .env.
MODEL_MISTRAL = os.getenv("MODEL_MISTRAL", "mistral")
MODEL_LLAMA3 = os.getenv("MODEL_LLAMA3", "llama3.1:8b")
MODEL_FINANCE_LLAMA = os.getenv("MODEL_FINANCE_LLAMA", "martain7r/finance-llama-8b:q4_k_m")
MODEL_JUDGE = os.getenv("MODEL_JUDGE", "qwen2.5:7b")
MODEL_EXTRACTION = os.getenv("MODEL_EXTRACTION", MODEL_MISTRAL)
MODEL_EMBEDDINGS = "BAAI/bge-base-en-v1.5"

# Temperature 0 makes the model pick the most likely token each time, so the same prompt gives
# the same answer and results can be reproduced. The seed is only sent to Ollama.
LLM_TEMPERATURE = 0
LLM_SEED = 42


POSTGRES_CONFIG = {
    "host": os.getenv("POSTGRES_HOST"),
    "port": os.getenv("POSTGRES_PORT"),
    "dbname": os.getenv("POSTGRES_DB"),
    "user": os.getenv("POSTGRES_USER"),
    "password": os.getenv("POSTGRES_PASSWORD"),
}
