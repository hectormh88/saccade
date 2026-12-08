"""Convex simplex ensemble blending and temperature scaling."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize, minimize_scalar


def simplex_grid(n_models: int, step: float = 0.05) -> list[list[float]]:
    """Generate convex weight vectors summing to 1.0 over ``n_models``."""
    if n_models == 1:
        return [[1.0]]
    if n_models == 2:
        ws = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)
        return [[float(w), float(1.0 - w)] for w in ws]
    if n_models == 3:
        grid: list[list[float]] = []
        steps = int(round(1.0 / step))
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                k = steps - i - j
                grid.append([i * step, j * step, k * step])
        return grid

    eff_step = max(step, 0.10)
    steps = int(round(1.0 / eff_step))
    out: list[list[float]] = []

    def _rec(rem_models: int, rem_steps: int, acc: list[float]) -> None:
        if rem_models == 1:
            out.append(acc + [rem_steps * eff_step])
            return
        for c in range(rem_steps + 1):
            _rec(rem_models - 1, rem_steps - c, acc + [c * eff_step])

    _rec(n_models, steps, [])
    return out


def _project_simplex(w: np.ndarray) -> np.ndarray:
    w_clip = np.maximum(w, 0.0)
    s = float(w_clip.sum())
    if s <= 1e-12:
        return np.full_like(w_clip, 1.0 / len(w_clip))
    return w_clip / s


def calibrate_classification_blend(
    logits_list: list[np.ndarray],
    y_eval: np.ndarray,
    *,
    l2_reg: float = 2e-3,
) -> tuple[list[float], float]:
    """Find optimal convex simplex weights over log-softmax probabilities and a scalar temperature.

    Uses fast continuous SLSQP optimization over the probability simplex with mild L2
    regularization toward uniform weights to prevent small-sample overfitting, followed
    by exact scalar temperature scaling on NLL.
    """
    m = len(logits_list)
    norm_lps = np.stack(
        [
            F.log_softmax(torch.from_numpy(lg.astype(np.float32)), dim=-1).numpy().astype(np.float64)
            for lg in logits_list
        ],
        axis=0,
    )  # [M, N, C]
    y_idx = np.asarray(y_eval, dtype=np.int64)
    n_samples = len(y_idx)
    unif = np.full(m, 1.0 / m, dtype=np.float64)

    def _nll_for_weights_temp(w: np.ndarray, temp: float) -> float:
        blended = np.tensordot(w, norm_lps, axes=(0, 0)) / max(temp, 1e-3)
        blended -= blended.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(blended).sum(axis=1))
        nll = float(np.mean(log_z - blended[np.arange(n_samples), y_idx]))
        return nll

    if m == 1:
        res_t = minimize_scalar(lambda t: _nll_for_weights_temp(unif, t), bounds=(0.25, 4.0), method="bounded")
        return [1.0], float(res_t.x)

    def _obj(params: np.ndarray) -> float:
        w = params[:m]
        temp = float(params[m])
        nll = _nll_for_weights_temp(w, temp)
        reg = l2_reg * float(np.sum((w - unif) ** 2))
        return nll + reg

    # Evaluate single-model starts + uniform start to avoid local minima
    best_val = float("inf")
    best_params = np.concatenate([unif, [1.0]])
    starts = [unif]
    # Also start from the best single model
    single_nlls = [_nll_for_weights_temp(np.eye(m)[i], 1.0) for i in range(m)]
    best_single = int(np.argmin(single_nlls))
    e_best = np.full(m, 0.05 / max(1, m - 1))
    e_best[best_single] = 0.95
    starts.append(e_best)

    bounds = [(0.0, 1.0)] * m + [(0.25, 4.0)]
    constraints = [{"type": "eq", "fun": lambda p: float(np.sum(p[:m]) - 1.0)}]

    for w0 in starts:
        x0 = np.concatenate([w0, [1.0]])
        res = minimize(
            _obj,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 200, "ftol": 1e-7},
        )
        if res.fun < best_val:
            best_val = float(res.fun)
            best_params = res.x.copy()

    w_opt = _project_simplex(best_params[:m])
    # Zero out negligible weights (< 1%) and renormalize
    w_opt = np.where(w_opt < 0.01, 0.0, w_opt)
    w_opt = _project_simplex(w_opt)

    res_t = minimize_scalar(
        lambda t: _nll_for_weights_temp(w_opt, t),
        bounds=(0.25, 4.0),
        method="bounded",
    )
    return [float(v) for v in w_opt], float(res_t.x)


def calibrate_regression_blend(
    preds_list: list[dict[str, np.ndarray]],
    y_eval: np.ndarray,
    *,
    normalizer: Any | None = None,
    l2_reg: float = 1e-3,
) -> tuple[list[float], float]:
    """Find optimal convex simplex weights and blended RMSE (in target space if ``normalizer`` is given)."""
    m = len(preds_list)
    y_eval_ref = normalizer.inverse_transform(y_eval) if normalizer is not None else np.asarray(y_eval, dtype=np.float64)
    y_std = max(float(np.std(y_eval_ref)), 1e-8)
    ym_stack = np.stack([np.asarray(p["y_mean"], dtype=np.float64) for p in preds_list], axis=0)  # [M, N]
    unif = np.full(m, 1.0 / m, dtype=np.float64)

    if m == 1:
        w_opt = np.array([1.0], dtype=np.float64)
    else:
        def _obj(w: np.ndarray) -> float:
            ym = np.tensordot(w, ym_stack, axes=(0, 0))
            ym_cmp = normalizer.inverse_transform(ym) if normalizer is not None else ym
            rmse_norm = float(np.sqrt(np.mean((ym_cmp - y_eval_ref) ** 2))) / y_std
            reg = l2_reg * float(np.sum((w - unif) ** 2))
            return rmse_norm + reg

        single_rmses = [_obj(np.eye(m)[i]) for i in range(m)]
        best_single = int(np.argmin(single_rmses))
        e_best = np.full(m, 0.05 / max(1, m - 1))
        e_best[best_single] = 0.95

        best_val = float("inf")
        best_w = unif.copy()
        bounds = [(0.0, 1.0)] * m
        constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]

        for w0 in (unif, e_best):
            res = minimize(
                _obj,
                w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 200, "ftol": 1e-8},
            )
            if res.fun < best_val:
                best_val = float(res.fun)
                best_w = res.x.copy()

        w_opt = _project_simplex(best_w)
        w_opt = np.where(w_opt < 0.01, 0.0, w_opt)
        w_opt = _project_simplex(w_opt)

    ym_blend = np.tensordot(w_opt, ym_stack, axes=(0, 0))
    ym_cmp = normalizer.inverse_transform(ym_blend) if normalizer is not None else ym_blend
    blended_rmse = float(np.sqrt(np.mean((ym_cmp - y_eval_ref) ** 2)))
    return [float(v) for v in w_opt], blended_rmse
