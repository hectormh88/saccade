"""Classification, regression, calibration, and predictive-interval evaluation metrics.

References
----------
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On Calibration of Modern Neural
  Networks" (Temperature Scaling), ICML 2017.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, r2_score, roc_auc_score

from .quantiles import QUANTILES_5, pinball_loss


def softmax_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable temperature-scaled softmax probabilities."""
    t = max(float(temperature), 1e-3)
    x = np.asarray(logits, dtype=np.float64) / t
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit a scalar softmax temperature minimizing cross-entropy NLL."""
    lg = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n = len(y)
    if n == 0:
        return 1.0

    def _nll(temp: float) -> float:
        p = softmax_temperature(lg, temp)
        p_true = np.clip(p[np.arange(n), y], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(_nll, bounds=(0.1, 5.0), method="bounded")
    return round(float(res.x), 4)


def compute_classification_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute accuracy, Macro-F1, ROC-AUC, NLL, Brier score, ECE, and mean confidence.

    Args:
        probs: Predicted class probabilities of shape ``(N, C)``.
        y_true: Integer class indices of shape ``(N,)``.
        n_bins: Number of confidence bins for Expected Calibration Error (ECE).

    Returns:
        Dictionary of scalar classification and calibration metrics.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n, k = p.shape
    if n == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "roc_auc": 0.0,
            "nll": 0.0,
            "brier": 0.0,
            "ece": 0.0,
            "mean_confidence": 0.0,
        }

    p = np.clip(p, 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)

    preds = np.argmax(p, axis=1)
    confs = np.max(p, axis=1)
    correct = (preds == y).astype(np.float64)

    accuracy = float(np.mean(correct))
    macro_f1 = float(f1_score(y, preds, labels=list(range(k)), average="macro", zero_division=0))

    try:
        if k == 2:
            roc_auc = float(roc_auc_score(y, p[:, 1]))
        else:
            roc_auc = float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    except ValueError:
        roc_auc = float("nan")

    p_true = np.clip(p[np.arange(n), y], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_true)))

    y_onehot = np.zeros_like(p)
    y_onehot[np.arange(n), y] = 1.0
    brier = float(np.mean(np.sum((p - y_onehot) ** 2, axis=1)))

    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(confs[mask].mean()))

    return {
        "n": int(n),
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "roc_auc": None if math.isnan(roc_auc) else round(roc_auc, 6),
        "nll": round(nll, 6),
        "brier": round(brier, 6),
        "ece": round(float(ece), 6),
        "mean_confidence": round(float(np.mean(confs)), 6),
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    q_preds: np.ndarray,
    quantiles: tuple[float, ...] = QUANTILES_5,
) -> dict[str, Any]:
    """Compute point accuracy (RMSE, MAE, R², Spearman) and interval metrics (Pinball, Cov90, Winkler90).

    Args:
        y_true: Ground-truth targets of shape ``(N,)``.
        y_pred: Point predictions of shape ``(N,)``.
        q_preds: 5-quantile predictions ``[q05, q25, q50, q75, q95]`` of shape ``(N, 5)``.
        quantiles: Quantile levels corresponding to columns of ``q_preds``.

    Returns:
        Dictionary of regression and uncertainty calibration metrics.
    """
    y = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    q = np.sort(np.asarray(q_preds, dtype=np.float64), axis=1)
    n = len(y)
    if n == 0:
        return {
            "n": 0,
            "rmse": 0.0,
            "mae": 0.0,
            "r2": 0.0,
            "spearman": 0.0,
            "pinball_mean": 0.0,
            "cov_90": 0.0,
            "width_90": 0.0,
            "winkler_90": 0.0,
            "cov_50": 0.0,
        }

    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    mae = float(np.mean(np.abs(y - pred)))
    r2 = float(r2_score(y, pred))
    sp = float(spearmanr(y, pred).statistic) if n > 1 else float("nan")
    pb = pinball_loss(y, q, quantiles=quantiles)

    lo90, hi90 = q[:, 0], q[:, 4]
    lo50, hi50 = q[:, 1], q[:, 3]
    cov_90 = float(np.mean((y >= lo90) & (y <= hi90)))
    cov_50 = float(np.mean((y >= lo50) & (y <= hi50)))
    width_90 = float(np.mean(hi90 - lo90))
    alpha = 0.10
    winkler_90 = float(
        np.mean(
            (hi90 - lo90)
            + (2.0 / alpha) * np.maximum(lo90 - y, 0.0)
            + (2.0 / alpha) * np.maximum(y - hi90, 0.0)
        )
    )

    return {
        "n": int(n),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "r2": round(r2, 6),
        "spearman": None if math.isnan(sp) else round(sp, 6),
        "pinball_mean": round(pb, 6),
        "cov_90": round(cov_90, 6),
        "width_90": round(width_90, 6),
        "winkler_90": round(winkler_90, 6),
        "cov_50": round(cov_50, 6),
    }
