"""Common evaluation metrics."""

from __future__ import annotations

import numpy as np


def relative_error(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.abs(y_pred - y_true) / (np.abs(y_true) + eps)


def rq1_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    re = relative_error(y_true, y_pred)
    return {
        "Avg.RE": float(np.mean(re)) if len(re) else float("nan"),
        "RE@0.2": float(np.mean(re <= 0.2)) if len(re) else float("nan"),
        "RE@0.5": float(np.mean(re <= 0.5)) if len(re) else float("nan"),
        "RE@1.0": float(np.mean(re <= 1.0)) if len(re) else float("nan"),
    }


def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"Precision": precision, "Recall": recall, "F1": f1}


def hit_at_k(rank_lists: list[list[str]], gold: list[str], k: int) -> float:
    if not rank_lists:
        return 0.0
    hit = 0
    for r, g in zip(rank_lists, gold):
        hit += int(g in r[:k])
    return hit / len(rank_lists)


def mrr(rank_lists: list[list[str]], gold: list[str]) -> float:
    if not rank_lists:
        return 0.0
    rr = 0.0
    for r, g in zip(rank_lists, gold):
        if g in r:
            rr += 1.0 / (r.index(g) + 1)
    return rr / len(rank_lists)
