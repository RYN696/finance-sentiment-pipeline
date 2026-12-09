# Finance Sentiment Pipeline

An end-to-end pipeline that collects financial news, classifies the sentiment of each article toward a target company, and explains each prediction in natural language. It compares a finance-specific encoder (FinBERT) with local LLMs (Mistral, Finance-Llama). It also tests whether retrieval-augmented generation (RAG) produces better-grounded explanations.

Everything runs locally: models are served with [Ollama](https://ollama.com), and the vector store is PostgreSQL with pgvector.

## Pipeline

```text
News APIs and RSS ─► Normalization and ─► Entity extraction ─► Sentiment classification ─► Justifications ─► LLM-as-judge ─► Benchmarks
(Alpha Vantage,      deduplication        (Mistral)            (FinBERT, Mistral,          (Llama 3.1,       (Qwen 2.5)        and dashboard
 Marketaux, RSS)                                                Finance-Llama)              with/without RAG)
                                                                       ▲
                                         PostgreSQL + pgvector ────────┘ evidence passages (BGE embeddings)
```

1. **Collection.** Articles come from the Alpha Vantage News Sentiment API, Marketaux and RSS feeds.
2. **Normalization.** Articles from every source are mapped to one schema. Exact duplicates are merged, and stories confirmed by several sources are flagged.
3. **Entity extraction.** Mistral identifies the target company, sector, event and risks for each article.
4. **Sentiment classification.** Each article is labelled positive, negative or neutral by FinBERT, Mistral and Finance-Llama.
5. **RAG vector store.** Articles are split into sentence-level passages and embedded with `BAAI/bge-base-en-v1.5`. The passages are stored in PostgreSQL with pgvector. When retrieving evidence, the article's own passages are excluded, so it cannot cite itself.
6. **Justifications.** An LLM explains each predicted label, with and without retrieved evidence.
7. **Evaluation.** Qwen 2.5 acts as a judge and scores each justification on seven criteria (faithfulness, relevance, completeness, clarity, hallucination, consistency, evidence grounding).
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
│   ├── collection/             # Alpha Vantage, Marketaux and RSS collectors
│   ├── preprocessing/          # normalization, merging and deduplication
│   ├── extraction/             # entity extraction
│   ├── sentiment/              # FinBERT, Mistral and Finance-Llama classifiers
│   ├── justification/          # justification generation, with and without RAG
│   ├── rag/                    # chunking, PostgreSQL + pgvector store, retrieval
│   ├── evaluation/             # LLM judge and benchmarks
│   └── utils/                  # parsing of model answers
├── dashboard/                  # Streamlit app
├── tests/                      # unit tests (no Ollama or PostgreSQL needed)
├── data/
│   ├── raw/                    # collected articles
│   ├── processed/              # normalized articles (articles_canonical.json)
│   ├── entities/               # extracted entities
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
- **Models:** Hugging Face Transformers (FinBERT), sentence-transformers (BGE embeddings), PyTorch, Ollama (Mistral, Llama 3.1, Finance-Llama, Qwen 2.5)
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

### 3. Install Ollama and pull the models

```bash
ollama pull mistral
ollama pull llama3.1:8b
ollama pull martain7r/finance-llama-8b:q4_k_m
ollama pull qwen2.5:7b
```

Model names can be changed in [src/finsent/config.py](src/finsent/config.py).

### 4. Configure the environment variables

```bash
cp .env.example .env
```

Then fill in `.env` with your own values:

```env
ALPHAVANTAGE_KEY=your_alphavantage_key
MARKETAUX_KEY=your_marketaux_key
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

### Run a single step

```bash
# Collection
python -m finsent.collection.alphavantage
python -m finsent.collection.marketaux
python -m finsent.collection.rss

# Normalization -> data/processed/articles_canonical.json
python -m finsent.preprocessing.normalize

# Entity extraction
python -m finsent.extraction.entities

# Sentiment classification -> data/sentiments/
python -m finsent.sentiment.finbert
python -m finsent.sentiment.mistral
python -m finsent.sentiment.finance_llama

# RAG vector store (creates the table and inserts the passages)
python -m finsent.rag.database

# Justifications
python -m finsent.justification.llama
python -m finsent.justification.rag                  # all models
python -m finsent.justification.rag --model mistral  # or llama, financellama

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

The unit tests cover parsing of model answers, sentence chunking, extraction of the judge's scores and the benchmark metrics. They need neither Ollama nor PostgreSQL.

```bash
pip install -e ".[dev]"
pytest
```

## Limitations

- **Reference labels.** They come from a vendor's sentiment score rather than human annotation.
- **Judge bias.** The LLM judge is itself a model, so its scores can be biased and should be read as relative, not absolute.
- **Prompt sensitivity.** LLM outputs depend on the prompt. All Ollama calls use temperature 0 and a fixed seed (`LLM_OPTIONS` in [config.py](src/finsent/config.py)), so reruns are reproducible on the same model version and hardware.
- **API limits.** Collection is limited by the free tiers of the news APIs.

## License

No license has been declared for this repository yet.
