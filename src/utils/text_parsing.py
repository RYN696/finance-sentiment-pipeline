import re

LABELS_VALIDES = ("positive", "negative", "neutral", "mixed")

def extraire_label(reponse):
    # Only captures a known label: avoids "neutraljustification" when the model
    # omits the line break, and tolerates "**", "[" or "\"" before the label.
    match = re.search(r"Sentiment\W*\s*(positive|negative|neutral|mixed)", reponse, re.IGNORECASE)
    if not match:
        # Some models (Finance-Llama) omit "Sentiment:" and answer "Neutral\n..." or "Positive sentiment due to..."
        match = re.match(r"\W*(positive|negative|neutral|mixed)\b", reponse, re.IGNORECASE)
    return match.group(1).lower() if match else "non_detecte"

def extraire_justification(reponse):
    match = re.search(r"Justification:\s*(.+)", reponse, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""

def normaliser_label(label):
    """Normalizes label variants (e.g. 'mixed' -> 'neutral', 'neutraljustification' -> 'neutral').
    Returns None if the label is unusable (e.g. 'non_detecte')."""
    if not label:
        return None
    label = label.lower()
    for valide in LABELS_VALIDES:
        if label.startswith(valide):
            return "neutral" if valide == "mixed" else valide
    return None


def normaliser_nom_critere(nom_critere):
    """Converts a criterion name like 'EvidenceGrounding' to 'evidence_grounding'.
    Ensures consistent naming, whichever script generates the evaluation."""
    return re.sub(r'(?<!^)(?=[A-Z])', '_', nom_critere).lower()

def extraire_champ(reponse, nom_champ):
    match = re.search(rf"{nom_champ}:\s*(.+)", reponse, re.IGNORECASE)
    return match.group(1).strip() if match else ""

def nettoyer_risques(texte):
    if texte.lower().startswith("aucun"):
        return "Aucun"
    return texte

def nettoyer_markdown(texte):
    return texte.replace("**", "").replace("*", "")