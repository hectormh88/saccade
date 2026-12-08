"""End-to-end CPU tests for SaccadeClassifier and SaccadeRegressor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

from saccade import SaccadeClassifier, SaccadeRegressor, detect_hardware_profile


def test_detect_hardware_profile() -> None:
    profile = detect_hardware_profile(device="cpu")
    assert profile.device == "cpu"
    assert profile.batch_size >= 1


def test_saccade_classifier_fit_predict_save_load(tmp_path: Path) -> None:
    X, y = make_classification(
        n_samples=120, n_features=6, n_informative=4, random_state=42
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df["cat"] = np.where(np.arange(120) % 2 == 0, "A", "B")

    clf = SaccadeClassifier(
        mode="tabular_only",
        n_folds=2,
        tabm_k=4,
        tabm_d_block=32,
        tabm_n_blocks=1,
        tabr_d_main=32,
        tabr_k_neighbors=16,
        device="cpu",
        random_state=42,
    )
    clf.fit(df, y)

    proba = clf.predict_proba(df)
    preds = clf.predict(df)
    assert proba.shape == (120, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert preds.shape == (120,)
    assert clf.score(df, y) > 0.7

    ckpt = tmp_path / "clf.pt"
    clf.save(ckpt)
    loaded = SaccadeClassifier.load(ckpt)
    np.testing.assert_allclose(loaded.predict_proba(df), proba, rtol=1e-4, atol=1e-4)


def test_saccade_regressor_fit_quantiles_save_load(tmp_path: Path) -> None:
    X, y = make_regression(
        n_samples=120, n_features=6, n_informative=4, noise=5.0, random_state=42
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])

    reg = SaccadeRegressor(
        mode="tabular_only",
        n_folds=2,
        target_transform="none",
        conformal_method="cqr",
        tabm_k=4,
        tabm_d_block=32,
        tabm_n_blocks=1,
        tabr_d_main=32,
        tabr_k_neighbors=16,
        gp_steps=30,
        device="cpu",
        random_state=42,
    )
    reg.fit(df, y)

    preds = reg.predict(df)
    quantiles = reg.predict_quantiles(df)
    assert preds.shape == (120,)
    assert set(quantiles.keys()) == {"q05", "q25", "q50", "q75", "q95"}
    q_mat = np.column_stack([quantiles[k] for k in sorted(quantiles.keys())])
    assert np.all(np.diff(q_mat, axis=1) >= -1e-6)
    assert reg.oof_rmse_ > 0.0 and np.isfinite(reg.oof_rmse_)
    assert reg.score(df, y) > 0.5

    ckpt = tmp_path / "reg.pt"
    reg.save(ckpt)
    loaded = SaccadeRegressor.load(ckpt)
    np.testing.assert_allclose(loaded.predict(df), preds, rtol=1e-4, atol=1e-4)


def test_regressor_log1p_conformal_modes_and_oof_rmse(tmp_path: Path) -> None:
    rng = np.random.default_rng(31)
    X = rng.normal(size=(100, 4))
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(4)])
    y = np.exp(4.0 + 0.5 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0.0, 0.15, size=100))

    for conformal in ("split", "none"):
        reg = SaccadeRegressor(
            mode="tabular_only",
            preset="fast",
            n_folds=2,
            target_transform="log1p",
            conformal_method=conformal,
            tabm_k=4,
            tabm_d_block=32,
            tabm_n_blocks=1,
            tabr_d_main=32,
            gp_steps=20,
            device="cpu",
            random_state=42,
        ).fit(df, y)
        preds = reg.predict(df)
        q = reg.predict_quantiles(df)
        q_mat = np.column_stack([q[k] for k in ("q05", "q25", "q50", "q75", "q95")])
        assert np.all(np.diff(q_mat, axis=1) >= -1e-6)
        assert reg.target_normalizer_.use_log1p is True
        assert reg.oof_rmse_ > 0.0 and np.isfinite(reg.oof_rmse_)
        # OOF RMSE should be on original target scale (order of tens), not normalized scale (< 1)
        assert reg.oof_rmse_ > 1.0

        if conformal == "split":
            ckpt = tmp_path / "reg_split.pt"
            reg.save(ckpt)
            loaded = SaccadeRegressor.load(ckpt)
            np.testing.assert_allclose(loaded.predict(df), preds, rtol=1e-4, atol=1e-4)
            q_loaded = loaded.predict_quantiles(df)
            for k in ("q05", "q25", "q50", "q75", "q95"):
                np.testing.assert_allclose(q_loaded[k], q[k], rtol=1e-4, atol=1e-4)
