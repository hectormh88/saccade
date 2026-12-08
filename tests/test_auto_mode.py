"""Unit tests for dataset-adaptive auto mode, presets, and classification PLE kernels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

from saccade import SaccadeClassifier, SaccadeRegressor, resolve_auto_plan
from saccade.models.kernels import KernelPLEClassifier, RidgePLEClassifier


def test_resolve_auto_plan_buckets_and_overrides() -> None:
    small = resolve_auto_plan(300, 6, 2, 0, n_classes=2, task="classification", preset="balanced")
    assert small.size_bucket == "small"
    assert small.tabm_d_block == 128
    assert small.tabm_dropout == 0.25
    assert small.enable_interactions is True
    assert len(small.tabm_specs) == 2

    large = resolve_auto_plan(8000, 10, 2, 0, task="regression", preset="fast")
    assert large.size_bucket == "large"
    assert large.tabm_d_block == 384
    assert large.n_folds == 3
    assert large.use_gp_experts is False
    assert len(large.tabm_specs) == 1

    best = resolve_auto_plan(
        1500, 8, 1, 0, task="regression", preset="best", tabm_d_block=512, n_folds=4
    )
    assert best.tabm_d_block == 512
    assert best.n_folds == 4
    assert len(best.tabm_specs) == 3
    assert len(best.tabr_specs) == 2


def test_classification_ple_kernel_heads() -> None:
    X, y = make_classification(n_samples=100, n_features=5, n_informative=3, random_state=0)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df["c"] = np.where(np.arange(100) % 2 == 0, "x", "y")

    ridge = RidgePLEClassifier([f"f{i}" for i in range(5)], ["c"], n_bins=8).fit(df, y)
    p_r = ridge.predict(df)
    assert p_r["probs"].shape == (100, 2)
    np.testing.assert_allclose(p_r["probs"].sum(axis=1), 1.0, atol=1e-5)

    kple = KernelPLEClassifier([f"f{i}" for i in range(5)], ["c"], n_bins=8).fit(df, y)
    p_k = kple.predict(df)
    assert p_k["probs"].shape == (100, 2)
    np.testing.assert_allclose(p_k["probs"].sum(axis=1), 1.0, atol=1e-5)


def test_presets_oof_and_save_load(tmp_path: Path) -> None:
    X, y = make_classification(n_samples=100, n_features=6, n_informative=4, random_state=7)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])

    clf = SaccadeClassifier(
        mode="tabular_only",
        preset="fast",
        n_folds=2,
        tabm_k=4,
        tabm_d_block=32,
        tabm_n_blocks=1,
        tabr_d_main=32,
        device="cpu",
        random_state=7,
    ).fit(df, y)

    assert clf.auto_plan_.preset == "fast"
    assert "ridge_ple" in clf.expert_names_
    proba = clf.predict_proba(df)
    assert proba.shape == (100, 2)

    ckpt = tmp_path / "clf_auto.pt"
    clf.save(ckpt)
    loaded = SaccadeClassifier.load(ckpt)
    assert loaded.auto_plan_.preset == "fast"
    np.testing.assert_allclose(loaded.predict_proba(df), proba, rtol=1e-4, atol=1e-4)

    Xr, yr = make_regression(n_samples=100, n_features=5, n_informative=3, noise=4.0, random_state=7)
    dfr = pd.DataFrame(Xr, columns=[f"f{i}" for i in range(5)])
    reg = SaccadeRegressor(
        mode="tabular_only",
        preset="fast",
        n_folds=2,
        tabm_k=4,
        tabm_d_block=32,
        tabm_n_blocks=1,
        tabr_d_main=32,
        gp_steps=20,
        device="cpu",
        random_state=7,
    ).fit(dfr, yr)
    assert reg.auto_plan_.preset == "fast"
    assert reg.score(dfr, yr) > 0.5


def test_frozen_text_hint_warning() -> None:
    import warnings

    import pytest

    from saccade import SaccadeHintWarning
    from saccade.estimator import _maybe_warn_frozen_text

    with pytest.warns(SaccadeHintWarning, match="mode='lora_text'"):
        _maybe_warn_frozen_text("frozen", ["review"], "cuda")

    with pytest.warns(SaccadeHintWarning, match="CUDA GPU"):
        _maybe_warn_frozen_text("frozen", ["review"], "cpu")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _maybe_warn_frozen_text("tabular_only", ["review"], "cpu")
        _maybe_warn_frozen_text("lora_text", ["review"], "cuda")
        _maybe_warn_frozen_text("frozen", [], "cuda")
    assert len(caught) == 0
