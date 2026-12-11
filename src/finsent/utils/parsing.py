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
    match = re.search(r"(?:Justification|Explanation|Reasoning|Reason)\s*:\s*(.+)", response, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    # Some models (Finance-Llama) answer "Neutral\nThe article ..." with no "Justification:" prefix
    match = re.match(r"\W*(?:Sentiment\W*)?(?:positive|negative|neutral|mixed)\b[\s.:,-]*\n\s*(.+)",
                     response, re.IGNORECASE | re.DOTALL)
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


def strip_markdown(text):
    return text.replace("**", "").replace("*", "")


def strip_code_fence(answer):
    """Some models wrap JSON in ```json ... ``` even in JSON mode."""
    match = re.match(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", answer, re.DOTALL)
    return match.group(1) if match else answer
