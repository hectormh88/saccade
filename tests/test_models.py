"""Unit tests for individual Saccade neural and kernel experts on CPU."""

from __future__ import annotations

import numpy as np
import pandas as pd

from saccade.models.kernels import (
    KernelPLEHead,
    MultiScaleARDGP,
    RidgePLEHead,
)
from saccade.models.tabm import (
    deserialize_tabm_ensemble,
    fit_tabm_ensemble,
    predict_tabm_ensemble,
    serialize_tabm_ensemble,
)
from saccade.models.tabr import (
    deserialize_tabr_ensemble,
    fit_tabr_ensemble,
    predict_tabr_ensemble,
    serialize_tabr_ensemble,
)


def test_kernel_experts_regression() -> None:
    rng = np.random.default_rng(0)
    df_tr = pd.DataFrame(rng.normal(size=(60, 4)), columns=["f0", "f1", "f2", "f3"])
    y_tr = (df_tr["f0"] * 2.0 - df_tr["f1"]).to_numpy(dtype=np.float64)
    df_va = pd.DataFrame(rng.normal(size=(20, 4)), columns=["f0", "f1", "f2", "f3"])

    ridge = RidgePLEHead(["f0", "f1", "f2", "f3"], [], n_bins=8).fit(df_tr, y_tr)
    pred_r = ridge.predict(df_va)
    assert pred_r["y_mean"].shape == (20,)
    assert np.isfinite(pred_r["y_mean"]).all()

    kple = KernelPLEHead(["f0", "f1", "f2", "f3"], [], n_bins=8).fit(df_tr, y_tr)
    pred_k = kple.predict(df_va)
    assert pred_k["y_mean"].shape == (20,)
    assert np.isfinite(pred_k["y_mean"]).all()

    gp = MultiScaleARDGP(["f0", "f1", "f2", "f3"]).fit(df_tr, y_tr, steps=30, device="cpu")
    pred_g = gp.predict(df_va, device="cpu")
    assert pred_g["y_mean"].shape == (20,)
    assert np.isfinite(pred_g["y_mean"]).all()


def test_tabm_fit_serialize_predict_cpu() -> None:
    rng = np.random.default_rng(11)
    df_tr = pd.DataFrame(rng.normal(size=(60, 4)), columns=["f0", "f1", "f2", "f3"])
    y_tr = (df_tr["f0"] + 0.5 * df_tr["f1"]).to_numpy(dtype=np.float64)
    df_va = pd.DataFrame(rng.normal(size=(20, 4)), columns=["f0", "f1", "f2", "f3"])

    ens = fit_tabm_ensemble(
        df_tr,
        y_tr,
        df_va,
        ["f0", "f1", "f2", "f3"],
        [],
        task="regression",
        n_folds=2,
        d_model=32,
        n_blocks=1,
        k=4,
        seed=42,
        device="cpu",
    )
    assert ens["eval_pred"]["y_mean"].shape == (20,)
    payload = serialize_tabm_ensemble(ens)
    restored = deserialize_tabm_ensemble(payload, device="cpu")
    pred2 = predict_tabm_ensemble(restored, df_va, device="cpu")
    np.testing.assert_allclose(ens["eval_pred"]["y_mean"], pred2["y_mean"], rtol=1e-4, atol=1e-4)


def test_tabr_fit_serialize_predict_cpu() -> None:
    rng = np.random.default_rng(13)
    df_tr = pd.DataFrame(rng.normal(size=(50, 4)), columns=["f0", "f1", "f2", "f3"])
    y_tr = (df_tr["f0"] > 0).to_numpy(dtype=np.int64)
    df_va = pd.DataFrame(rng.normal(size=(15, 4)), columns=["f0", "f1", "f2", "f3"])

    ens = fit_tabr_ensemble(
        df_tr,
        y_tr,
        df_va,
        ["f0", "f1", "f2", "f3"],
        [],
        task="classification",
        n_classes=2,
        n_folds=2,
        d_main=32,
        top_k=10,
        seed=42,
        device="cpu",
    )
    assert ens["eval_pred"]["logits"].shape == (15, 2)
    payload = serialize_tabr_ensemble(ens)
    restored = deserialize_tabr_ensemble(payload, device="cpu")
    pred2 = predict_tabr_ensemble(restored, df_va, device="cpu")
    np.testing.assert_allclose(ens["eval_pred"]["logits"], pred2["logits"], rtol=1e-4, atol=1e-4)


def test_realmlp_and_ard_gp_classifier_cpu() -> None:
    from saccade.models.kernels import MultiScaleARDGPClassifier, UniversalKrigingARDGP
    from saccade.models.realmlp import (
        deserialize_realmlp_ensemble,
        fit_realmlp_ensemble,
        predict_realmlp_ensemble,
        serialize_realmlp_ensemble,
    )
    from saccade.preprocessing import CategoricalTEOHEEncoder

    rng = np.random.default_rng(19)
    df = pd.DataFrame(
        {
            "f0": rng.normal(size=60),
            "f1": rng.normal(size=60),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=60)),
        }
    )
    y_cls = (df["f0"] - 0.5 * df["f1"] > 0).to_numpy(dtype=np.int64)
    y_reg = (df["f0"] * 2.0 + df["f1"]).to_numpy(dtype=np.float64)

    enc = CategoricalTEOHEEncoder(["cat"], task="classification", n_classes=2)
    te = enc.fit_transform(df, y_cls, seed=42)
    assert te.shape[0] == 60 and te.shape[1] >= 1
    assert enc.transform(df).shape == te.shape

    rmlp = fit_realmlp_ensemble(
        df, y_cls, ["f0", "f1"], ["cat"], task="classification", n_classes=2, n_folds=2, hidden_dim=32, device="cpu"
    )
    assert rmlp["oof_pred"]["probs"].shape == (60, 2)
    restored = deserialize_realmlp_ensemble(serialize_realmlp_ensemble(rmlp), device="cpu")
    pred_r = predict_realmlp_ensemble(restored, df, device="cpu")
    assert pred_r["probs"].shape == (60, 2)

    ard_cls, loo_ard = MultiScaleARDGPClassifier(["f0", "f1"], ["cat"]).fit_with_loo(
        df, y_cls, steps=15, device="cpu"
    )
    assert loo_ard["probs"].shape == (60, 2)
    assert ard_cls.predict(df, device="cpu")["probs"].shape == (60, 2)

    uk = UniversalKrigingARDGP(["f0", "f1"], ["cat"], n_bins=8).fit(df, y_reg, steps=15, device="cpu")
    uk_pred = uk.predict(df, device="cpu")
    assert uk_pred["y_mean"].shape == (60,)
    assert uk_pred["quantiles"].shape == (60, 9)


def test_ridge_and_kernel_ple_to_from_dict_roundtrip() -> None:
    rng = np.random.default_rng(23)
    df = pd.DataFrame(
        {
            "f0": rng.normal(size=70),
            "f1": rng.normal(size=70),
            "cat": pd.Categorical(rng.choice(["x", "y", "z"], size=70)),
        }
    )
    df.loc[0, "f0"] = np.nan
    df.loc[1, "cat"] = np.nan
    y = (df["f0"].fillna(0.0) * 1.5 - df["f1"]).to_numpy(dtype=np.float64)

    ridge = RidgePLEHead(["f0", "f1"], ["cat"], n_bins=8).fit(df, y)
    p_r1 = ridge.predict(df)
    ridge2 = RidgePLEHead.from_dict(ridge.to_dict())
    assert abs(ridge2.resid_std_ - ridge.resid_std_) < 1e-9
    p_r2 = ridge2.predict(df)
    np.testing.assert_allclose(p_r1["y_mean"], p_r2["y_mean"], atol=1e-6)
    np.testing.assert_allclose(p_r1["quantiles"], p_r2["quantiles"], atol=1e-6)

    kple, loo = KernelPLEHead(["f0", "f1"], ["cat"], n_bins=8).fit_with_loo(df, y, device="cpu")
    assert loo["y_mean"].shape == (70,)
    p_k1 = kple.predict(df)
    kple2 = KernelPLEHead.from_dict(kple.to_dict())
    assert abs(kple2.resid_std_ - kple.resid_std_) < 1e-9
    p_k2 = kple2.predict(df)
    np.testing.assert_allclose(p_k1["y_mean"], p_k2["y_mean"], atol=1e-6)
    np.testing.assert_allclose(p_k1["quantiles"], p_k2["quantiles"], atol=1e-6)


def test_kernel_ple_classifier_multiclass_and_unseen_cats() -> None:
    from saccade.models.kernels import KernelPLEClassifier

    rng = np.random.default_rng(29)
    df_tr = pd.DataFrame(
        {
            "f0": rng.normal(size=90),
            "f1": rng.normal(size=90),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=90)),
        }
    )
    df_tr.loc[0, "cat"] = np.nan
    y_tr = np.array([i % 3 for i in range(90)], dtype=np.int64)

    clf = KernelPLEClassifier(["f0", "f1"], ["cat"], n_bins=8).fit(df_tr, y_tr, seed=42)
    df_te = pd.DataFrame(
        {
            "f0": rng.normal(size=15),
            "f1": rng.normal(size=15),
            "cat": pd.Categorical(["unseen_1", "a", np.nan] * 5),
        }
    )
    out = clf.predict(df_te)
    assert out["probs"].shape == (15, 3)
    np.testing.assert_allclose(out["probs"].sum(axis=1), 1.0, atol=1e-5)
    assert np.isfinite(out["logits"]).all()
