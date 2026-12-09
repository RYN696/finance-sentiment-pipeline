import re

VALID_LABELS = ("positive", "negative", "neutral", "mixed")

def extract_label(response):
    # Only captures a known label: avoids "neutraljustification" when the model
    # omits the line break, and tolerates "**", "[" or "\"" before the label.
    match = re.search(r"Sentiment\W*\s*(positive|negative|neutral|mixed)", response, re.IGNORECASE)
    if not match:
        # Some models (Finance-Llama) omit "Sentiment:" and answer "Neutral\n..." or "Positive sentiment due to..."
        match = re.match(r"\W*(positive|negative|neutral|mixed)\b", response, re.IGNORECASE)
    # "non_detecte" is the value already stored in the saved result files
    return match.group(1).lower() if match else "non_detecte"

def extract_justification(response):
    match = re.search(r"Justification:\s*(.+)", response, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""

def normalize_label(label):
    """Normalizes label variants (e.g. 'mixed' -> 'neutral', 'neutraljustification' -> 'neutral').
    Returns None if the label is unusable (e.g. 'non_detecte')."""
    if not label:
        return None
    label = label.lower()
    for valid in VALID_LABELS:
        if label.startswith(valid):
            return "neutral" if valid == "mixed" else valid
    return None


def normalize_criterion_name(criterion_name):
    """Converts a criterion name like 'EvidenceGrounding' to 'evidence_grounding'.
    Ensures consistent naming, whichever script generates the evaluation."""
    return re.sub(r'(?<!^)(?=[A-Z])', '_', criterion_name).lower()

def extract_field(response, field_name):
    match = re.search(rf"{field_name}:\s*(.+)", response, re.IGNORECASE)
    return match.group(1).strip() if match else ""

def clean_risks(text):
    # The extraction prompt asks for "Aucun" when there is no risk; that value is kept in the data files
    if text.lower().startswith("aucun"):
        return "Aucun"
    return text

def strip_markdown(text):
    return text.replace("**", "").replace("*", "")
