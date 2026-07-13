"""Pure unit tests for scoring — no network, no artifacts. Runnable today."""

from issue_eval.scorer import agreement_rate, score_against_gold


def test_perfect_prediction():
    gold = {"1": "bug", "2": "question", "3": "security"}
    preds = {"1": "bug", "2": "question", "3": "security"}
    s = score_against_gold(preds, gold)
    assert s["accuracy"] == 1.0
    assert s["macro_f1"] == 1.0
    assert s["n_correct"] == 3


def test_failed_prediction_counts_as_miss():
    gold = {"1": "bug", "2": "question"}
    preds = {"1": "bug", "2": None}  # a parse/api failure
    s = score_against_gold(preds, gold)
    assert s["n_scored"] == 2
    assert s["n_correct"] == 1
    assert s["accuracy"] == 0.5


def test_scores_only_gold_ids():
    gold = {"1": "bug"}
    preds = {"1": "bug", "2": "enhancement", "999": "other"}  # extras ignored
    s = score_against_gold(preds, gold)
    assert s["n_scored"] == 1


def test_agreement_rate():
    a = {"1": "bug", "2": "question", "3": "other"}
    b = {"1": "bug", "2": "documentation", "3": "other"}
    assert agreement_rate(a, b) == 2 / 3
