# Stage Finance Sentiment

Ce projet a pour objectif de collecter, nettoyer, enrichir et analyser des actualités financières afin d’évaluer automatiquement le sentiment associé à des entreprises et de comparer plusieurs approches d’analyse de texte en finance.

Le pipeline couvre :
- la collecte d’articles depuis plusieurs sources,
- la normalisation et la fusion des données,
- l’extraction d’entités et de contexte financier,
- la classification du sentiment avec plusieurs modèles,
- la génération de justifications explicatives,
- l’évaluation comparative des performances,
- la visualisation des résultats dans un tableau de bord Streamlit.

## Objectif du projet

L’objectif principal est d’explorer comment un système peut détecter le sentiment de nouvelles financières à partir d’articles de presse, puis expliquer ce sentiment en langage naturel.

Le projet compare notamment :
- FinBERT, un modèle spécialisé en finance,
- Mistral via Ollama,
- une approche RAG (retrieval augmented generation) avec recherche vectorielle,
- des évaluations de justifications à l’aide de modèles LLM.

## Aperçu fonctionnel

Le projet s’articule autour de plusieurs étapes :
1. collecte de données depuis Alpha Vantage, Marketaux et RSS,
2. normalisation et fusion des articles,
3. déduplication et consolidation des sources,
4. création d’une base vectorielle PostgreSQL,
5. classification du sentiment,
6. génération de justifications,
7. benchmarking des modèles,
8. affichage des résultats dans un dashboard.

## Structure du dépôt

```text
finance-sentiment-pipeline/
├── src/finsent/                # le pipeline, sous forme de package Python
│   ├── config.py               # chemins des données, modèles, connexion PostgreSQL
│   ├── pipeline.py             # orchestrateur (python -m finsent.pipeline)
│   ├── collection/             # collecte : Alpha Vantage, Marketaux, RSS
│   ├── preprocessing/          # normalisation, fusion et déduplication
│   ├── extraction/             # extraction d’entités
│   ├── sentiment/              # classification du sentiment (FinBERT, Mistral, Finance-Llama)
│   ├── justification/          # génération des justifications (sans et avec RAG)
│   ├── rag/                    # découpage en passages, base PostgreSQL + pgvector, recherche
│   ├── evaluation/             # LLM-juge et benchmarks
│   └── utils/                  # parsing des réponses des modèles
├── dashboard/                  # application Streamlit (hors du package)
├── data/
│   ├── raw/                    # articles bruts collectés
│   ├── processed/              # articles normalisés (articles_canonical.json)
│   ├── entities/               # entités extraites
│   ├── sentiments/             # sorties de sentiment, un fichier par modèle
│   ├── justifications/         # justifications générées
│   ├── evaluation/             # scores du LLM-juge, un fichier par méthode
│   └── reports/                # benchmarks finaux
├── pyproject.toml              # description du package et dépendances
├── requirements.txt            # dépendances directes, versions figées
├── .env.example                # modèle des variables d'environnement
└── .env                        # clés API et paramètres PostgreSQL (non versionné)
```

## Sources de données

Le projet exploite plusieurs sources d’actualités :
- Alpha Vantage News Sentiment API,
- Marketaux,
- flux RSS,
- données internes déjà préparées dans le dossier data/.

Les fichiers historiques présents dans data/ permettent de réutiliser les résultats sans relancer la collecte.

## Stack technique

- Python 3.10+
- pandas, numpy, scikit-learn
- transformers
- sentence-transformers
- PyTorch
- ollama
- PostgreSQL + psycopg2
- Streamlit
- python-dotenv

## Prérequis

### 1) Créer l’environnement virtuel

```bash
python -m venv venv
```

Sous Windows :

```powershell
venv\Scripts\activate
```

Sous macOS/Linux :

```bash
source venv/bin/activate
```

### 2) Installer les dépendances

```bash
pip install -r requirements.txt
pip install -e .            # installe le package finsent (imports sans sys.path)
```

### 3) Installer Ollama et les modèles LLM

Ce projet repose sur Ollama pour exécuter certains modèles locaux.

```bash
ollama pull mistral
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
```

Les modèles référencés dans la configuration peuvent être ajustés dans [src/finsent/config.py](src/finsent/config.py).

### 4) Configurer les variables d’environnement

Copiez le modèle fourni puis remplissez vos propres valeurs :

```bash
cp .env.example .env
```

```env
ALPHAVANTAGE_KEY=votre_cle_alpha_vantage
MARKETAUX_KEY=votre_cle_marketaux
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=finance_sentiment
POSTGRES_USER=postgres
POSTGRES_PASSWORD=votre_mot_de_passe
```

> Le projet utilise PostgreSQL pour la banque vectorielle RAG. Le script de création de table est dans [src/finsent/rag/database.py](src/finsent/rag/database.py).

## Pipeline de traitement

### 1) Collecte des données

```bash
python -m finsent.collection.alphavantage
python -m finsent.collection.marketaux
python -m finsent.collection.rss
```

Les fichiers sont enregistrés dans le dossier data/raw/.

### 2) Normalisation et nettoyage

```bash
python -m finsent.preprocessing.normalize
```

Cela produit un fichier canonique dans data/processed/articles_canonical.json.

### 3) Extraction d’entités

```bash
python -m finsent.extraction.entities
```

### 4) Analyse de sentiment

Différentes méthodes sont utilisées :

```bash
python -m finsent.sentiment.finbert
python -m finsent.sentiment.mistral
python -m finsent.sentiment.finance_llama
```

Les résultats sont enregistrés dans data/sentiments/.

### 5) Génération de justifications

```bash
python -m finsent.justification.llama
python -m finsent.justification.rag          # all models, or --model llama mistral financellama
```

### 6) Base vectorielle RAG

Avant utilisation de la partie RAG, il faut créer la table et peupler la base :

```bash
python -m finsent.rag.database
```

La recherche sémantique est ensuite gérée dans [src/finsent/rag/retrieval.py](src/finsent/rag/retrieval.py).

### 7) Évaluation des modèles

```bash
python -m finsent.evaluation.llm_judge
python -m finsent.evaluation.benchmark_sentiment
python -m finsent.evaluation.benchmark_justification
```

Les résultats sont stockés dans data/reports/ et data/evaluation/.

## Dashboard

Le projet embarque un tableau de bord Streamlit pour visualiser :
- le nombre d’articles traités,
- le meilleur modèle de sentiment,
- les benchmarks,
- la distribution des sentiments,
- les résultats RAG,
- le flux de news Mistral.

Pour le lancer :

```bash
streamlit run dashboard/app.py
```

## Résultats typiques attendus

Le projet produit des artefacts dans les dossiers suivants :
- data/raw/ : données sources brutes,
- data/processed/ : données normalisées,
- data/sentiments/ : labels de sentiment,
- data/justifications/ : explications générées,
- data/evaluation/ : scores de qualité,
- data/reports/ : benchmarks globaux.

## Bonnes pratiques

- Garder un fichier .env local et ne pas le versionner.
- Vérifier que Ollama tourne avant d’exécuter les scripts LLM.
- Vérifier les paramètres PostgreSQL avant de lancer la partie RAG.
- Ne pas relancer des imports lourds sans nécessité dans le même shell.
- Réexécuter la normalisation si les données brutes ont changé.

## Limites et axes d’amélioration

- le projet repose sur des modèles locaux et des services externes (Alpha Vantage, Ollama, PostgreSQL),
- la qualité des justifications dépend fortement du prompt et du modèle choisi,
- la gestion des erreurs réseau ou des limites API peut être améliorée.

## Contexte du projet

Ce dépôt correspond à un prototype de pipeline d’intelligence artificielle appliqué à l’analyse du sentiment financier à partir d’articles de presse.

Il a pour vocation de servir de base de démonstration, de benchmark et de prototypage pour des analyses de marchés financiers assistées par IA.

## Licence

Aucune licence spécifique n’a été déclarée dans ce dépôt. Vérifiez les règles internes du projet avant toute diffusion ou exploitation commerciale.
