import json
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DIR, REPORTS_DIR, JUSTIFICATIONS_DIR, ENTITIES_DIR


def load_json(path):
    """Loads and returns the JSON content of the given file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_canonical_articles_count():
    """Reads articles_canonical.json and returns the total number of unique articles"""
    json_path = PROCESSED_DIR / "articles_canonical.json"
    
    try:
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                articles = json.load(f)
                if isinstance(articles, list):
                    return len(articles)
        return 0
    except Exception:
        return 0

def get_best_sentiment_model():
    """Reads benchmark_sentiments.json and returns the best model and its accuracy"""

    
    json_path = REPORTS_DIR / "benchmark_sentiments.json"
    
    try:
        if json_path.exists():
            # Load the data into a pandas DataFrame
            with open(json_path, "r", encoding="utf-8") as f:
                df = pd.DataFrame(json.load(f))
            
            if not df.empty and "accuracy" in df.columns:
                # Find the row with the highest accuracy
                best_row_idx = df["accuracy"].astype(float).idxmax()
                best_model_row = df.loc[best_row_idx]
                
                # Get the method and the raw value
                model_name = best_model_row.get("methode", "N/A")
                accuracy_val = float(best_model_row["accuracy"])
                
                return model_name, accuracy_val
        return "N/A", 0.0
    except Exception:
        return "N/A", 0.0


def get_best_rag_model():
    """Reads benchmark_justifications.json and returns the model with the best SCORE GLOBAL"""
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from config import REPORTS_DIR
    
    json_path = REPORTS_DIR / "benchmark_justifications.json"
    
    try:
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # Go straight to the dictionary under the "SCORE GLOBAL" key
            score_global_data = data.get("SCORE GLOBAL", {})
            
            if score_global_data:
                # max() finds the key (model name) with the highest value
                best_model_name = max(score_global_data, key=score_global_data.get)
                best_score = float(score_global_data[best_model_name])
                
                return best_model_name, best_score
                
        return "N/A", 0.0
    except Exception:
        return "N/A", 0.0
def get_sentiment_benchmark_table():
    """Reads benchmark_sentiments.json and returns a clean DataFrame sorted by performance"""
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from config import REPORTS_DIR
    
    json_path = REPORTS_DIR / "benchmark_sentiments.json"
    
    try:
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            df = pd.DataFrame(data)
            if not df.empty:
                # Optional: rename or reorder the columns to match the mockup
                # Expected columns: methode, articles (or n_articles), accuracy, macro_f1, kappa, mcc
                if "accuracy" in df.columns:
                    df = df.sort_values(by="accuracy", ascending=False)
                return df
        return pd.DataFrame()
    except Exception:
        return pd.DataFrame()

def get_native_sentiment_distribution():
    """Reads articles_canonical.json and counts the native sentiment distribution"""
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from config import PROCESSED_DIR
    
    json_path = PROCESSED_DIR / "articles_canonical.json"
    
    try:
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                articles = json.load(f)
            
            # Collect all normalized sentiments
            sentiments = []
            for a in articles:
                # Apply the same conversion logic if not done yet
                label = a.get("native_sentiment_label")
                score = a.get("native_sentiment_score")
                
                if label:
                    if label in ["Bullish", "Somewhat-Bullish", "Positive"]: sentiments.append("Positive")
                    elif label in ["Bearish", "Somewhat-Bearish", "Negative"]: sentiments.append("Negative")
                    else: sentiments.append("Neutral")
                elif score is not None:
                    if float(score) > 0.15: sentiments.append("Positive")
                    elif float(score) < -0.15: sentiments.append("Negative")
                    else: sentiments.append("Neutral")
            
            # Build a clean count DataFrame for Plotly
            if sentiments:
                df_counts = pd.Series(sentiments).value_counts().reset_index()
                df_counts.columns = ["Sentiment", "Count"]
                return df_counts
                
        return pd.DataFrame(columns=["Sentiment", "Count"])
    except Exception:
        return pd.DataFrame(columns=["Sentiment", "Count"])



def get_rag_benchmark_table():
    """Reads benchmark_justifications.json, transposes the data and formats it for display"""
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from config import REPORTS_DIR
    
    json_path = REPORTS_DIR / "benchmark_justifications.json"
    
    try:
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # 1. Load and transpose IMMEDIATELY (.T) so models become columns
            df = pd.DataFrame(data).T
            
            # 2. Turn the index (which now holds the metrics) into a column
            df = df.reset_index().rename(columns={"index": "Metric"})
            
            # 3. Capitalize the metric names for display
            df["Metric"] = df["Metric"].str.capitalize()
            
            # Optional: replace system names with clean hyphenated labels
            rename_dict = {
                "Faithfulness": "Faithfulness",
                "Relevance": "Relevance",
                "Completeness": "Completeness",
                "Clarity": "Clarity",
                "Hallucination": "Hallucination",
                "Consistency": "Consistency",
                "Evidencegrounding": "Evidence Grounding",
                "Score global": "SCORE GLOBAL"
            }
            df["Metric"] = df["Metric"].map(rename_dict).fillna(df["Metric"])
            
            return df
        return pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def load_mistral_news_data():
    """
    Safely loads and merges the data for the Mistral news carousel.
    The join on article_id ignores stray whitespace.
    """
    try:
        # 1. Load the canonical articles
        articles_path = PROCESSED_DIR / "articles_canonical.json"
        articles_list = load_json(articles_path) if articles_path.exists() else []
        
        # 2. Load the Mistral predictions file
        mistral_path = JUSTIFICATIONS_DIR / "mistral_justifications.json"
        mistral_data = load_json(mistral_path) if mistral_path.exists() else []
        
        # Index by cleaned article_id
        predictions_map = {str(p["article_id"]).strip(): p for p in mistral_data if "article_id" in p}
        
        # 3. Safely load the Mistral entities
        entities_path = Path(__file__).resolve().parent.parent / "entities" / "entities_mistral.json"
        if not entities_path.exists():
            entities_path = ENTITIES_DIR / "entities_mistral.json"
            
        entities_data = load_json(entities_path) if entities_path.exists() else []
        # Index by cleaned article_id
        entities_map = {str(e["article_id"]).strip(): e for e in entities_data if "article_id" in e}

        # 4. Merge all the data
        combined_carousel_data = []
        
        for art in articles_list:
            art_id = art.get("article_id")
            if not art_id:
                continue
                
            clean_id = str(art_id).strip()
            pred = predictions_map.get(clean_id, {})
            ent = entities_map.get(clean_id, {})
            
            # Keep the article only if it has a Mistral prediction
            if clean_id in predictions_map:
                combined_carousel_data.append({
                    "article_id": art_id,
                    "title": pred.get("title", art.get("title", "No Title")),
                    "text": art.get("text", art.get("summary", "No Content Available...")),
                    "source": art.get("source_name", "Financial News").upper(),
                    "entreprise_cible": art.get("entreprise_cible", ""),
                    
                    # Read the exact Mistral keys
                    "sentiment": str(pred.get("mistral_label", "Neutral")).capitalize(),
                    "justification": pred.get("mistral_justification", "Aucune justification disponible."),
                    
                    # Read the entity keys (secteur, evenement, risques)
                    "secteur": ent.get("secteur", ent.get("Secteur", "N/A")),
                    "evenement": ent.get("evenement", ent.get("Événement", "N/A")),
                    "risques": ent.get("risques", ent.get("Risques", "Aucun"))
                })
                
        return combined_carousel_data
    except Exception:
        return []

def get_all_entreprises():
    """Returns the sorted list of all companies in articles_canonical.json"""
    json_path = PROCESSED_DIR / "articles_canonical.json"
    try:
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                articles = json.load(f)
            entreprises = sorted(set(a.get("entreprise_cible", "") for a in articles if a.get("entreprise_cible")))
            return entreprises
        return []
    except Exception:
        return []