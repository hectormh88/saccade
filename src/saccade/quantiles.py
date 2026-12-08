"""Non-crossing quantile reconstruction and Conformalized Quantile Regression (CQR).

References
----------
- Y. Romano, E. Patterson, E. J. Candès, "Conformalized Quantile Regression",
  NeurIPS 2019.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

QUANTILES_9: tuple[float, ...] = (0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95)
QUANTILES_5: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)
QUANTILES_5_IDX: tuple[int, ...] = (0, 2, 4, 6, 8)


def reconstruct_quantiles_9(raw: torch.Tensor) -> torch.Tensor:
    """Reconstruct 9 strictly non-crossing quantiles outward from the median ``q50`` (index 4).

    At zero initialization, ``softplus(-1.5) ≈ 0.20`` produces symmetric quantiles
    ``[-0.8, -0.6, -0.4, -0.2, 0.0, +0.2, +0.4, +0.6, +0.8]`` with zero median bias.

    Args:
        raw: Unconstrained tensor of shape ``(..., 9)``.

    Returns:
        Monotonically non-decreasing quantile tensor of shape ``(..., 9)``.
    """
    q50 = raw[..., 4:5]
    d_lo = F.softplus(raw[..., :4] - 1.5) + 1e-4
    d_hi = F.softplus(raw[..., 5:] - 1.5) + 1e-4
    lo_cum = torch.cumsum(d_lo.flip(-1), dim=-1).flip(-1)
    hi_cum = torch.cumsum(d_hi, dim=-1)
    return torch.cat([q50 - lo_cum, q50, q50 + hi_cum], dim=-1)


def pinball_loss(
    y_true: np.ndarray,
    q_preds: np.ndarray,
    quantiles: tuple[float, ...] = QUANTILES_5,
) -> float:
    """Compute mean pinball (quantile) loss across all specified quantile levels."""
    y = np.asarray(y_true, dtype=np.float64)[:, None]
    q = np.asarray(q_preds, dtype=np.float64)
    taus = np.asarray(quantiles, dtype=np.float64)[None, :]
    err = y - q
    return float(np.mean(np.maximum(taus * err, (taus - 1.0) * err)))


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 0.0
    q_level = min(1.0, math.ceil((1.0 - alpha) * (n + 1)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def _to_q5(z_q: np.ndarray) -> np.ndarray:
    """Normalize a 5-quantile or 9-quantile array to shape ``(N, 5)`` matching ``QUANTILES_5``."""
    q = np.asarray(z_q, dtype=np.float64)
    if q.ndim == 2 and q.shape[1] == len(QUANTILES_9):
        q = q[:, QUANTILES_5_IDX]
    return np.sort(q, axis=1)


def fit_cqr_deltas(z_true_eval: np.ndarray, z_q_eval: np.ndarray) -> dict[str, float]:
    """Fit Conformalized Quantile Regression (CQR) deltas for 90% and 50% intervals.

    Accepts either a 5-quantile array ``[q05, q25, q50, q75, q95]`` of shape ``(N, 5)``
    or a 9-quantile array of shape ``(N, 9)`` (automatically sliced to ``QUANTILES_5``).

    Args:
        z_true_eval: Normalized ground-truth targets of shape ``(N,)``.
        z_q_eval: Predicted quantile array of shape ``(N, 5)`` or ``(N, 9)``.

    Returns:
        Dictionary with ``"delta_90"`` and ``"delta_50"``.
    """
    y = np.asarray(z_true_eval, dtype=np.float64)
    q = _to_q5(z_q_eval)
    scores_90 = np.maximum(q[:, 0] - y, y - q[:, 4])
    scores_50 = np.maximum(q[:, 1] - y, y - q[:, 3])
    return {
        "delta_90": round(_conformal_quantile(scores_90, alpha=0.10), 6),
        "delta_50": round(_conformal_quantile(scores_50, alpha=0.50), 6),
    }


def apply_cqr_deltas(z_q: np.ndarray, delta_90: float, delta_50: float) -> np.ndarray:
    """Apply CQR deltas to 5- or 9-quantile predictions while preserving non-crossing monotonicity."""
    q = _to_q5(z_q)
    q50 = q[:, 2]
    q25 = np.minimum(q[:, 1] - float(delta_50), q50)
    q05 = np.minimum(q[:, 0] - float(delta_90), q25)
    q75 = np.maximum(q[:, 3] + float(delta_50), q50)
    q95 = np.maximum(q[:, 4] + float(delta_90), q75)
    return np.stack([q05, q25, q50, q75, q95], axis=1)


def fit_split_conformal_radii(z_true_eval: np.ndarray, z_pred_eval: np.ndarray) -> dict[str, float]:
    """Fit symmetric split-conformal radii for point-prediction regressors."""
    res = np.abs(np.asarray(z_true_eval, dtype=np.float64) - np.asarray(z_pred_eval, dtype=np.float64))
    r_90 = max(0.0, _conformal_quantile(res, alpha=0.10))
    r_50 = min(r_90, max(0.0, _conformal_quantile(res, alpha=0.50)))
    return {
        "r_90": round(r_90, 6),
        "r_50": round(r_50, 6),
    }


def apply_split_conformal_radii(z_pred: np.ndarray, r_90: float, r_50: float) -> np.ndarray:
    """Construct ``[q05, q25, q50, q75, q95]`` from point predictions and conformal radii."""
    p = np.asarray(z_pred, dtype=np.float64)
    return np.stack([p - r_90, p - r_50, p, p + r_50, p + r_90], axis=1)
