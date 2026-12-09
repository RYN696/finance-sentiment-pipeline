import json
import re
import sys
from pathlib import Path
import psycopg2
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import PROCESSED_DIR, POSTGRES_CONFIG, MODEL_EMBEDDINGS

def split_sentences(text):
    """Splits into sentences only on . ! ? followed by a space and then a capital letter, digit or quote.
    A plain split(".") cut "$94.9 billion", "3.5%" or "Vanguard Group Inc., and ..." into pieces."""
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“\'])', text)
    return [s.strip() for s in sentences if len(s.strip()) > 10]

def split_into_chunks(text, sentences_per_chunk=2):
    sentences = split_sentences(text)
    return [" ".join(sentences[i:i + sentences_per_chunk]) for i in range(0, len(sentences), sentences_per_chunk)]

def populate():
    with open(PROCESSED_DIR / "articles_canonical.json", "r", encoding="utf-8") as f:
        articles = json.load(f)

    print("Loading the embedding model...")
    model = SentenceTransformer(MODEL_EMBEDDINGS)

    conn = psycopg2.connect(**POSTGRES_CONFIG)
    cur = conn.cursor()

    # Empty the table before repopulating
    cur.execute("TRUNCATE TABLE article_passages RESTART IDENTITY")

    total_chunks = 0
    for i, article in enumerate(articles):
        full_text = f"{article['title']}. {article['text']}"
        chunks = split_into_chunks(full_text)

        if not chunks:
            continue

        embeddings = model.encode(chunks, show_progress_bar=False)

        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            cur.execute(
                """INSERT INTO article_passages (article_id, title, entreprise_cible, chunk_text, chunk_index, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)""",
                (article["article_id"], article["title"], article["entreprise_cible"], chunk, idx, emb.tolist())
            )
            total_chunks += 1

        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(articles)} articles processed, {total_chunks} chunks inserted...")
            conn.commit()

    conn.commit()
    cur.close()
    conn.close()

    print(f"\nDone! {total_chunks} chunks inserted from {len(articles)} articles.")

if __name__ == "__main__":
    populate()
