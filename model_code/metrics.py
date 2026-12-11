"""Imbalance-appropriate evaluation metrics for fraud detection models."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from . import config as C


def tpr_and_precision_at_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fpr_target: float = 0.05,
) -> tuple[float, float]:
    """Compute recall (TPR) and precision at the threshold achieving `fpr_target`."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    recall = float(np.interp(fpr_target, fpr, tpr))
    # Precision at the operating point closest to fpr_target (<= fpr_target)
    idx = np.searchsorted(fpr, fpr_target, side="right") - 1
    idx = int(np.clip(idx, 0, len(thresholds) - 1))
    thr = thresholds[idx]
    flagged = y_prob >= thr
    k = int(flagged.sum())
    prec = float(y_true[flagged].mean()) if k > 0 else 0.0
    return recall, prec


def best_f1_summary(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Maximum F1 across PR curve (informational only; business threshold is chosen downstream)."""
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    denom = prec[:-1] + rec[:-1]
    f1 = np.divide(
        2.0 * prec[:-1] * rec[:-1],
        denom,
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0,
    )
    if len(f1) == 0:
        return {"best_f1": 0.0, "precision_at_best_f1": 0.0, "recall_at_best_f1": 0.0, "threshold_at_best_f1": 0.5}
    best_i = int(np.argmax(f1))
    return {
        "best_f1": round(float(f1[best_i]), 4),
        "precision_at_best_f1": round(float(prec[best_i]), 4),
        "recall_at_best_f1": round(float(rec[best_i]), 4),
        "threshold_at_best_f1": round(float(thr[best_i]), 6),
    }


def evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute comprehensive imbalance-appropriate metrics for one binary slice."""
    y = np.asarray(y_true, dtype=np.int32)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    base = float(y.mean())
    auc_pr = float(average_precision_score(y, p))
    roc = float(roc_auc_score(y, p))
    rec5, prec5 = tpr_and_precision_at_fpr(y, p, 0.05)
    rec1, prec1 = tpr_and_precision_at_fpr(y, p, 0.01)
    f1_info = best_f1_summary(y, p)
    return {
        "rows": int(len(y)),
        "fraud": int(y.sum()),
        "base_rate": round(base, 6),
        "auc_pr": round(auc_pr, 5),
        "auc_pr_lift": round(auc_pr / base, 2) if base > 0 else 0.0,
        "roc_auc": round(roc, 5),
        "recall_at_5pct_fpr": round(rec5, 4),
        "precision_at_5pct_fpr": round(prec5, 4),
        "recall_at_1pct_fpr": round(rec1, 4),
        "precision_at_1pct_fpr": round(prec1, 4),
        "brier_score": round(float(brier_score_loss(y, p)), 6),
        "log_loss": round(float(log_loss(y, p)), 6),
        **f1_info,
    }


def evaluate_by_type(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tx_type: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Evaluate metrics on combined TRANSFER+CASH_OUT and each type separately."""
    tx_type = np.asarray(tx_type, dtype=str)
    out = {"COMBINED": evaluate_binary(y_true, y_prob)}
    for t in C.FRAUD_TYPES:
        m = tx_type == t
        if m.any():
            out[t] = evaluate_binary(y_true[m], y_prob[m])
    return out
