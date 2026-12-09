import sys
from pathlib import Path
import psycopg2
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import POSTGRES_CONFIG, MODEL_EMBEDDINGS

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_EMBEDDINGS)
    return _model

def rechercher_passages_similaires(texte_article, entreprise_cible=None, k=5, exclure_article_id=None):
    """Returns the k passages closest to the text.
    exclure_article_id: id of the current article, to exclude its own passages.
    Without it, the article's own chunks are always the closest match
    and RAG just feeds the article back to the model."""
    model = get_model()
    embedding = model.encode([texte_article])[0].tolist()

    conditions, params = [], [embedding]
    if entreprise_cible is not None:
        conditions.append("entreprise_cible = %s")
        params.append(entreprise_cible)
    if exclure_article_id is not None:
        conditions.append("article_id <> %s")
        params.append(exclure_article_id)
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    params.append(k)

    conn = psycopg2.connect(**POSTGRES_CONFIG)
    cur = conn.cursor()

    cur.execute(
         f"""SELECT article_id, title, chunk_text, embedding <=> %s::vector AS distance
            FROM article_passages
            {where}
            ORDER BY distance ASC
            LIMIT %s""",
         params
    )

    resultats = cur.fetchall()
    cur.close()
    conn.close()

    return [
        {"article_id": r[0], "title": r[1], "chunk_text": r[2], "distance": r[3]}
        for r in resultats
    ]

if __name__ == "__main__":
    resultats = rechercher_passages_similaires("Apple reported record quarterly revenue", entreprise_cible="Apple")
    for r in resultats:
        print(f"[{r['distance']:.3f}] {r['title']} -> {r['chunk_text'][:100]}")