"""Splits article text into small passages (chunks) for the vector database."""
import re


def split_sentences(text):
    """Splits into sentences only on . ! ? followed by a space and then a capital letter, digit or quote.
    A plain split(".") cut "$94.9 billion", "3.5%" or "Vanguard Group Inc., and ..." into pieces."""
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“\'])', text)
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def split_into_chunks(text, sentences_per_chunk=2):
    sentences = split_sentences(text)
    return [" ".join(sentences[i:i + sentences_per_chunk]) for i in range(0, len(sentences), sentences_per_chunk)]
