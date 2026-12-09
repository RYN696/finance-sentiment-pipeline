from finsent.evaluation.llm_judge import CRITERIA, extract_scores


def test_extract_scores_accepts_common_formats():
    answer = (
        "Faithfulness: [4]\n"
        "**Relevance:** 5\n"
        "Completeness: 3/5\n"
        "clarity - 2\n"
        "Hallucination: [1]\n"
        "Consistency: 5\n"
        "EvidenceGrounding: 4\n"
    )
    assert extract_scores(answer) == {
        "Faithfulness": 4,
        "Relevance": 5,
        "Completeness": 3,
        "Clarity": 2,
        "Hallucination": 1,
        "Consistency": 5,
        "EvidenceGrounding": 4,
    }


def test_extract_scores_missing_criterion_is_none():
    scores = extract_scores("Faithfulness: 4")
    assert scores["Faithfulness"] == 4
    assert all(scores[c] is None for c in CRITERIA if c != "Faithfulness")


def test_extract_scores_rejects_out_of_range_values():
    scores = extract_scores("Faithfulness: 0\nRelevance: 9")
    assert scores["Faithfulness"] is None
    assert scores["Relevance"] is None
