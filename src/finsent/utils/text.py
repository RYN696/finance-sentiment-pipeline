"""Text comparison shared by normalization, company matching and quote verification."""
import re
import unicodedata


def comparable(text):
    """Lowercase ASCII letters and digits separated by single spaces, so texts can be compared despite
    accents, quote marks, punctuation or spacing: "Sanofi’s Q2" -> "sanofi s q2", "Moët" -> "moet".

    Punctuation becomes a space before accents are removed: removing a curly apostrophe first would
    glue words together ("Sanofi’s" -> "sanofis")."""
    if not text:
        return ""
    text = re.sub(r"[\W_]+", " ", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())
