"""Unit tests for saccade.quantiles, saccade.metrics, and saccade.calibration."""

from __future__ import annotations

import numpy as np
import torch

from saccade.calibration import (
    calibrate_classification_blend,
    calibrate_regression_blend,
)
from saccade.metrics import (
    compute_classification_metrics,
    compute_regression_metrics,
    fit_temperature,
    softmax_temperature,
)
from saccade.quantiles import (
    apply_cqr_deltas,
    apply_split_conformal_radii,
    fit_cqr_deltas,
    fit_split_conformal_radii,
    reconstruct_quantiles_9,
)


def test_reconstruct_and_cqr_quantiles_monotonic() -> None:
    rng = np.random.default_rng(42)
    y = rng.normal(0.0, 1.0, size=200)
    raw = torch.randn(200, 9)
    q9 = reconstruct_quantiles_9(raw).numpy()
    assert q9.shape == (200, 9)
    assert np.all(np.diff(q9, axis=1) >= -1e-6)

    deltas = fit_cqr_deltas(y, q9)
    q5_cal = apply_cqr_deltas(q9, deltas["delta_90"], deltas["delta_50"])
    assert q5_cal.shape == (200, 5)
    assert np.all(np.diff(q5_cal, axis=1) >= -1e-6)
    coverage_90 = float(np.mean((y >= q5_cal[:, 0]) & (y <= q5_cal[:, 4])))
    assert coverage_90 >= 0.85


def test_split_conformal_radii() -> None:
    rng = np.random.default_rng(1)
    y = rng.normal(size=150)
    pred = y + rng.normal(0.0, 0.4, size=150)
    radii = fit_split_conformal_radii(y, pred)
    q5 = apply_split_conformal_radii(pred, radii["r_90"], radii["r_50"])
    assert q5.shape == (150, 5)
    assert np.all(np.diff(q5, axis=1) >= -1e-6)


def test_classification_calibration_and_metrics() -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, size=120)
    logits_good = np.column_stack([-2.0 * (2 * y - 1), 2.0 * (2 * y - 1)]) + rng.normal(0, 0.5, (120, 2))
    logits_bad = rng.normal(0, 1.0, (120, 2))

    weights, temp = calibrate_classification_blend([logits_good, logits_bad], y)
    assert abs(sum(weights) - 1.0) < 1e-6
    assert weights[0] > weights[1]
    assert temp > 0

    proba = softmax_temperature(logits_good, fit_temperature(logits_good, y))
    metrics = compute_classification_metrics(proba, y)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert metrics["nll"] >= 0.0


def test_regression_calibration_and_metrics() -> None:
    rng = np.random.default_rng(5)
    y = rng.normal(10.0, 2.0, size=100)
    p1 = y + rng.normal(0.0, 0.2, size=100)
    p2 = y + rng.normal(0.0, 2.0, size=100)
    q1 = np.column_stack([p1 - 0.5, p1 - 0.25, p1, p1 + 0.25, p1 + 0.5])
    q2 = np.column_stack([p2 - 1.0, p2 - 0.5, p2, p2 + 0.5, p2 + 1.0])

    weights, rmse = calibrate_regression_blend(
        [{"y_mean": p1, "quantiles": q1}, {"y_mean": p2, "quantiles": q2}],
        y,
    )
    assert abs(sum(weights) - 1.0) < 1e-6
    assert weights[0] > weights[1]
    expected_rmse = float(np.sqrt(np.mean(((weights[0] * p1 + weights[1] * p2) - y) ** 2)))
    assert rmse > 0.0
    assert abs(rmse - expected_rmse) < 1e-6
    assert rmse < 1.0

    metrics = compute_regression_metrics(y, p1, q1)
    assert metrics["rmse"] > 0
    assert metrics["r2"] > 0.9
    assert metrics["winkler_90"] > 0


def test_calibrate_regression_blend_with_normalizer_and_single_model() -> None:
    from saccade.preprocessing import TargetNormalizer

    rng = np.random.default_rng(17)
    y_raw = np.exp(rng.normal(4.0, 0.8, size=120))
    norm = TargetNormalizer.fit(y_raw, log_target=True)
    y_norm = norm.transform(y_raw)

    p1 = y_norm + rng.normal(0.0, 0.08, size=120)
    p2 = y_norm + rng.normal(0.0, 0.50, size=120)
    q1 = np.tile(p1[:, None], (1, 9))
    q2 = np.tile(p2[:, None], (1, 9))

    weights, rmse = calibrate_regression_blend(
        [{"y_mean": p1, "quantiles": q1}, {"y_mean": p2, "quantiles": q2}],
        y_norm,
        normalizer=norm,
    )
    assert abs(sum(weights) - 1.0) < 1e-6
    assert weights[0] > weights[1]
    blended_raw = norm.inverse_transform(weights[0] * p1 + weights[1] * p2)
    expected_rmse = float(np.sqrt(np.mean((blended_raw - y_raw) ** 2)))
    assert abs(rmse - expected_rmse) < 1e-5

    # Single-model edge case
    w_single, rmse_single = calibrate_regression_blend(
        [{"y_mean": p1, "quantiles": q1}],
        y_norm,
        normalizer=norm,
    )
    assert w_single == [1.0]
    expected_single = float(np.sqrt(np.mean((norm.inverse_transform(p1) - y_raw) ** 2)))
    assert abs(rmse_single - expected_single) < 1e-5
