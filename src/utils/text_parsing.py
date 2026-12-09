import re

LABELS_VALIDES = ("positive", "negative", "neutral", "mixed")

def extraire_label(reponse):
    # Ne capture qu'un label connu : évite "neutraljustification" quand le modèle
    # n'insère pas de retour à la ligne, et tolère "**", "[" ou "\"" avant le label.
    match = re.search(r"Sentiment\W*\s*(positive|negative|neutral|mixed)", reponse, re.IGNORECASE)
    if not match:
        # Certains modèles (Finance-Llama) omettent "Sentiment:" et répondent "Neutral\n..." ou "Positive sentiment due to..."
        match = re.match(r"\W*(positive|negative|neutral|mixed)\b", reponse, re.IGNORECASE)
    return match.group(1).lower() if match else "non_detecte"

def extraire_justification(reponse):
    match = re.search(r"Justification:\s*(.+)", reponse, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""

def normaliser_label(label):
    """Uniformise les variantes (ex: 'mixed' -> 'neutral', 'neutraljustification' -> 'neutral').
    Retourne None si le label n'est pas exploitable (ex: 'non_detecte')."""
    if not label:
        return None
    label = label.lower()
    for valide in LABELS_VALIDES:
        if label.startswith(valide):
            return "neutral" if valide == "mixed" else valide
    return None


def normaliser_nom_critere(nom_critere):
    """Convertit un nom de critère type 'EvidenceGrounding' en 'evidence_grounding'.
    Garantit un nommage cohérent, peu importe le script qui génère l'évaluation."""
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