"""PostgreSQL + pgvector database for RAG: creates the passages table and fills it with embedded chunks.

Usage (from the project root):
    python -m finsent.rag.database    # create the table if needed, then (re)populate it
"""
import json
import psycopg2
from sentence_transformers import SentenceTransformer

from finsent.config import PROCESSED_DIR, POSTGRES_CONFIG, MODEL_EMBEDDINGS
from finsent.rag.chunking import split_into_chunks


def create_table():
    conn = psycopg2.connect(**POSTGRES_CONFIG)
    cur = conn.cursor()

    # The VECTOR type comes from the pgvector extension, which must be enabled once per database
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS article_passages (
            id SERIAL PRIMARY KEY,
            article_id TEXT,
            title TEXT,
            entreprise_cible TEXT,
            chunk_text TEXT,
            chunk_index INTEGER,
            embedding VECTOR(768)
        )
    """)

    conn.commit()
    cur.close()
    conn.close()
    print("Table 'article_passages' created successfully.")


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


def build():
    create_table()
    populate()


if __name__ == "__main__":
    build()
