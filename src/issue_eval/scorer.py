"""Scoring: pure functions over prediction records and gold labels. No network, no I/O.

Deliberately independent of the solver/runner so scoring can be unit-tested and re-run
without touching the API.
"""

from __future__ import annotations

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .config import LABELS

NONE = "__none__"  # a failed/unparseable prediction — kept explicit so it hurts recall honestly


def score_against_gold(predictions: dict[str, str | None], gold: dict[str, str]) -> dict:
    """predictions: id -> predicted label (or None). gold: id -> true label.

    Scores only the ids present in gold (the evaluation corpus). Failed predictions are
    kept as an explicit NONE bucket rather than dropped, so they lower recall.

    We compute accuracy directly (correct/total) and average macro-F1 over the classes
    actually present in the gold set — sklearn's classification_report is avoided here
    because it (a) swaps its 'accuracy' key for 'micro avg' when a predicted label is
    outside `labels`, and (b) divides macro-avg by every listed label even at zero support.
    """
    ids = [i for i in gold if i in predictions]
    if not ids:  # no gold overlap (e.g. a --limit run that missed the gold issues)
        return {
            "n_scored": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "per_class": {
                lab: {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0}
                for lab in LABELS
            },
            "confusion_matrix": [[0] * len(LABELS) for _ in LABELS],
            "cm_labels": list(LABELS),
            "n_correct": 0,
        }
    y_true = [gold[i] for i in ids]
    y_pred = [predictions[i] or NONE for i in ids]

    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0
    )
    per_class = {
        lab: {
            "precision": float(p[k]),
            "recall": float(r[k]),
            "f1-score": float(f1[k]),
            "support": int(support[k]),
        }
        for k, lab in enumerate(LABELS)
    }
    present = support > 0  # classes that appear in the gold subset
    macro_f1 = float(f1[present].mean()) if present.any() else 0.0
    total_support = int(support.sum())
    weighted_f1 = float((f1 * support).sum() / total_support) if total_support else 0.0

    correct = sum(1 for t, pr in zip(y_true, y_pred, strict=True) if t == pr)
    accuracy = correct / len(ids) if ids else 0.0

    cm_labels = LABELS + ([NONE] if NONE in y_pred else [])
    cm = confusion_matrix(y_true, y_pred, labels=cm_labels).tolist()
    return {
        "n_scored": len(ids),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
        "cm_labels": cm_labels,
        "n_correct": correct,
    }


def agreement_rate(pred_a: dict[str, str | None], pred_b: dict[str, str | None]) -> float:
    """Headline unscored metric: fraction of shared ids where both models agree."""
    shared = [i for i in pred_a if i in pred_b]
    if not shared:
        return 0.0
    agree = sum(1 for i in shared if pred_a[i] == pred_b[i])
    return agree / len(shared)
