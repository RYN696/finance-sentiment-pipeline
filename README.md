# Finance Sentiment Pipeline

[![Tests](https://github.com/RYN696/finance-sentiment-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/RYN696/finance-sentiment-pipeline/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end pipeline that collects financial news, classifies the sentiment of each article toward a target company, and explains each prediction in natural language. It compares a finance-specific encoder (FinBERT) with local LLMs (Mistral, Finance-Llama). It also tests whether retrieval-augmented generation (RAG) produces better-grounded explanations.

The LLMs run on any OpenAI-compatible provider, chosen in `.env`: [Ollama](https://ollama.com) on your own machine or a free cloud GPU, or a hosted API (Groq, Gemini). The vector store is PostgreSQL with pgvector.

## Pipeline

```text
News APIs and RSS ─► Normalization and ─► Entity extraction ─► Sentiment classification ─► Justifications ─► LLM-as-judge ─► Benchmarks
(Alpha Vantage,      deduplication        (Mistral)            (FinBERT, Mistral,          (Llama 3.1,       (Qwen 2.5)        and dashboard
 Marketaux, RSS)                                                Finance-Llama)              with/without RAG)
                                                                       ▲
                                         PostgreSQL + pgvector ────────┘ evidence passages (BGE embeddings)
```

1. **Collection.** Articles come from the Alpha Vantage News Sentiment API, Marketaux and RSS feeds.
2. **Normalization.** Articles from every source are mapped to one schema, with cleaned text and ISO 8601 UTC dates. Articles without usable text or that never mention the company they were collected for are removed (news APIs return many off-topic articles), and copies of the same article are merged.
3. **Information extraction.** One structured LLM call per article returns every company it names, with its role (subject, investor, competitor…) and the sentiment of the news for that company, plus the events and the risks, each chosen from a fixed list of types. Every item comes with a quote from the article, and the code checks that the quote really appears in the text. Companies are linked to a reference table that gives their ticker and GICS sector.
4. **Sentiment classification.** Each article is labelled positive, negative or neutral by FinBERT, Mistral and Finance-Llama. The two LLMs get the same prompt and answer in the same JSON schema, so the comparison only changes the model.
5. **RAG vector store.** Articles are split into sentence-level passages and embedded with `BAAI/bge-base-en-v1.5`. The passages are stored in PostgreSQL with pgvector. When retrieving evidence, the article's own passages are excluded, so it cannot cite itself.
6. **Justifications.** Llama 3.1 (explaining the FinBERT labels), Mistral and Finance-Llama explain each predicted label, each with and without retrieved evidence. All six methods share one prompt; with RAG, only the evidence block is filled, so the benchmark measures the effect of the evidence alone.
7. **Evaluation.** An LLM judge (Qwen 2.5 by default) scores each justification on seven criteria (faithfulness, relevance, completeness, clarity, hallucination, consistency, evidence grounding).
8. **Dashboard.** A Streamlit app presents the benchmarks, the sentiment distribution and a news feed with the extracted entities.

## Results

Sentiment agreement with the reference labels, on articles that have one:

| Model | Articles | Accuracy | Macro-F1 | Cohen's κ | MCC |
|---|---:|---:|---:|---:|---:|
| **Mistral** | 254 | **0.618** | **0.567** | **0.326** | **0.331** |
| FinBERT | 254 | 0.508 | 0.462 | 0.209 | 0.215 |
| Finance-Llama | 253 | 0.490 | 0.425 | 0.157 | 0.163 |

The reference labels come from Alpha Vantage's own sentiment score, not from human annotation, so these numbers measure agreement with that score rather than ground truth. The dataset contains 344 articles after deduplication.

## Repository structure

```text
finance-sentiment-pipeline/
├── src/finsent/                # the pipeline, as an installable Python package
│   ├── config.py               # data paths, model names, PostgreSQL connection
│   ├── pipeline.py             # orchestrator (python -m finsent.pipeline)
│   ├── llm.py                  # one client for every LLM provider (Ollama, Groq, Gemini)
│   ├── reference.py            # followed companies: ticker, GICS sector, name variants
│   ├── collection/             # Alpha Vantage, Marketaux and RSS collectors
│   ├── preprocessing/          # normalization, merging and deduplication
│   ├── extraction/             # structured information extraction and its output schema
│   ├── sentiment/              # FinBERT, Mistral and Finance-Llama classifiers
│   ├── justification/          # justification generation, with and without RAG
│   ├── rag/                    # chunking, PostgreSQL + pgvector store, retrieval
│   ├── evaluation/             # LLM judge and benchmarks
│   └── utils/                  # parsing of model answers
├── dashboard/                  # Streamlit app
├── notebooks/                  # full pipeline run on a free Kaggle GPU
├── tests/                      # unit tests (no Ollama or PostgreSQL needed)
├── data/
│   ├── raw/                    # collected articles
│   ├── processed/              # normalized articles (articles_canonical.json)
│   ├── entities/               # extracted companies, events and risks
│   ├── sentiments/             # sentiment results, one file per model
│   ├── justifications/         # generated justifications
│   ├── evaluation/             # LLM-judge scores, one file per method
│   └── reports/                # final benchmarks
├── pyproject.toml              # package metadata and dependencies
├── requirements.txt            # pinned direct dependencies
└── .env.example                # template for environment variables
```

The `data/` folder holds the results of a full run, so the benchmarks and the dashboard work without collecting new articles or running any model.

## Tech stack

- **Python 3.10+:** pandas, NumPy, scikit-learn
- **Models:** Hugging Face Transformers (FinBERT), sentence-transformers (BGE embeddings), PyTorch; Mistral, Llama 3.1, Finance-Llama and Qwen 2.5 through an OpenAI-compatible client (Ollama, Groq, Gemini)
- **Storage:** PostgreSQL with pgvector, psycopg2
- **Dashboard:** Streamlit and Plotly
- **Testing:** pytest

## Installation

### 1. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2. Install the dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### 3. Choose where the LLMs run

All LLM calls go through [src/finsent/llm.py](src/finsent/llm.py), which talks to any OpenAI-compatible API. Set `LLM_PROVIDER` in `.env`:

| Provider | Best for | Setup |
|---|---|---|
| `ollama` (default) | Full runs on a machine with a large enough GPU, or a free Kaggle GPU; fully local | Install [Ollama](https://ollama.com) and pull the models (below) |
| `groq` | Fast runs and a large judge model, within free daily quotas | Free API key from [console.groq.com](https://console.groq.com) in `GROQ_API_KEY` |
| `gemini` | Same, with Google's models | Free API key from [Google AI Studio](https://aistudio.google.com) in `GEMINI_API_KEY` |

The judge can use its own provider (`JUDGE_PROVIDER`), for example generation on Ollama and judging with a larger model on Groq. Each provider names its models differently, so the model names can be set in `.env` too (`MODEL_MISTRAL`, `MODEL_LLAMA3`, `MODEL_FINANCE_LLAMA`, `MODEL_JUDGE`). Finance-Llama is only available through Ollama.

Models for the default Ollama setup:

```bash
ollama pull mistral
ollama pull llama3.1:8b
ollama pull martain7r/finance-llama-8b:q4_k_m
ollama pull qwen2.5:7b
```

Rate limits are retried automatically with backoff. If a daily quota runs out, the run stops with a message; continue it later with `--resume`.

### 4. Configure the environment variables

```bash
cp .env.example .env
```

Then fill in `.env` with your own values:

```env
ALPHAVANTAGE_KEY=your_alphavantage_key
MARKETAUX_KEY=your_marketaux_key
LLM_PROVIDER=ollama
JUDGE_PROVIDER=ollama
GROQ_API_KEY=your_groq_key        # only for the groq provider
GEMINI_API_KEY=your_gemini_key    # only for the gemini provider
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=finance_sentiment
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_password
```

The RAG steps need a PostgreSQL database with the [pgvector](https://github.com/pgvector/pgvector) extension installed on the server. The `rag` step enables it in the database (`CREATE EXTENSION IF NOT EXISTS vector`), which requires a user allowed to create extensions.

## Usage

### Run the whole pipeline

```bash
python -m finsent.pipeline                # every step except collection
python -m finsent.pipeline --list         # list the steps
python -m finsent.pipeline --only sentiment benchmarks
python -m finsent.pipeline --from rag     # start from a given step
```

Collection is skipped by default, because it calls external APIs with rate limits. Run it explicitly with `--only collection`.

The steps that call an LLM once per article save their results after every article. If a run is interrupted, add `--resume` to continue where it stopped instead of starting over:

```bash
python -m finsent.pipeline --from justifications --resume
```

### Run on a free Kaggle GPU

A full run makes about 3,000 LLM calls, which takes many hours on a laptop GPU. [notebooks/kaggle_full_run.ipynb](notebooks/kaggle_full_run.ipynb) runs it on Kaggle's free GPU instead:

1. On [kaggle.com](https://www.kaggle.com), create a notebook with **File → Import Notebook** and upload the file.
2. In the session options, choose the **GPU T4 x2** accelerator and turn **Internet** on (this needs a phone-verified account).
3. Click **Save Version → Save & Run All (Commit)**. The run continues in the background, about 3 to 5 hours.
4. Download `results.zip` from the version's **Output** tab and unzip it into `data/`.

The notebook installs PostgreSQL with pgvector and Ollama, checks every model and the database before the long run, and records the commit, models and GPU in `run_info.json`.

### Run a single step

```bash
# Collection
python -m finsent.collection.alphavantage
python -m finsent.collection.marketaux
python -m finsent.collection.rss

# Normalization -> data/processed/articles_canonical.json
python -m finsent.preprocessing.normalize

# Information extraction -> data/entities/entities.json
python -m finsent.extraction.entities

# Sentiment classification -> data/sentiments/
python -m finsent.sentiment.finbert
python -m finsent.sentiment.llm_sentiment                         # Mistral and Finance-Llama
python -m finsent.sentiment.llm_sentiment --model financellama    # or mistral

# RAG vector store (creates the table and inserts the passages)
python -m finsent.rag.database

# Justifications
python -m finsent.justification.justify                               # all models, with and without RAG
python -m finsent.justification.justify --model mistral --mode rag    # models: llama, mistral, financellama; modes: plain, rag

# Evaluation -> data/evaluation/ and data/reports/
python -m finsent.evaluation.llm_judge
python -m finsent.evaluation.benchmark_sentiment
python -m finsent.evaluation.benchmark_justification
```

### Dashboard

```bash
streamlit run dashboard/app.py
```

## Tests

The unit tests cover parsing of model answers, sentence chunking, the LLM client (with a fake HTTP server), resuming runs, the information extraction (schema, company linking, quote checks), the shared sentiment and justification prompts, extraction of the judge's scores and the benchmark metrics. They need no LLM, no API key and no PostgreSQL.

```bash
pip install -e ".[dev]"
pytest
```

## Limitations

- **Reference labels.** They come from a vendor's sentiment score rather than human annotation.
- **Judge bias.** The LLM judge is itself a model, so its scores can be biased and should be read as relative, not absolute.
- **Prompt sensitivity.** LLM outputs depend on the prompt. All LLM calls use temperature 0, plus a fixed seed on Ollama ([config.py](src/finsent/config.py)), so local reruns are reproducible on the same model version and hardware. Hosted APIs do not guarantee identical answers and may update their models, so record the provider and model names with each run.
- **API limits.** Collection is limited by the free tiers of the news APIs.

## License

The code is released under the [MIT License](LICENSE). The article titles and summaries in `data/` belong to their publishers; they are included only so the results can be reproduced.
