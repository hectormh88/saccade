"""Unit tests for saccade.preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from saccade.preprocessing import (
    NumericInteractionTransformer,
    PLETabularPreprocessor,
    TargetNormalizer,
    ensure_dataframe,
    infer_column_types,
)


def test_ensure_dataframe_from_numpy() -> None:
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    df = ensure_dataframe(arr)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["f0", "f1"]
    assert df.shape == (2, 2)


def test_infer_column_types_detects_num_cat_text() -> None:
    df = pd.DataFrame(
        {
            "age": np.arange(30, dtype=float),
            "city": ["madrid", "paris", "berlin"] * 10,
            "review": [f"This is a long free text review number {i} with many words." for i in range(30)],
        }
    )
    num_cols, cat_cols, text_cols = infer_column_types(df)
    assert num_cols == ["age"]
    assert cat_cols == ["city"]
    assert text_cols == ["review"]


def test_target_normalizer_roundtrip_auto_log1p() -> None:
    rng = np.random.default_rng(0)
    y = np.exp(rng.normal(2.0, 1.2, size=200))
    norm = TargetNormalizer.fit(y, log_target="auto")
    y_t = norm.transform(y)
    assert norm.use_log1p is True
    y_back = norm.inverse_transform(y_t)
    np.testing.assert_allclose(y_back, y, rtol=1e-5, atol=1e-5)


def test_ple_preprocessor_and_interactions() -> None:
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=80),
            "x2": rng.normal(loc=5.0, size=80),
            "cat": rng.choice(["a", "b", "c"], size=80),
        }
    )
    y = (df["x1"] * df["x2"]).to_numpy(dtype=np.float64)

    ple = PLETabularPreprocessor(num_cols=["x1", "x2"], cat_cols=["cat"], n_bins=8).fit(df)
    out = ple.transform(df)
    assert out["x_ple"].shape[0] == 80
    assert np.isfinite(out["x_ple"]).all()

    inter = NumericInteractionTransformer(num_cols=["x1", "x2"], max_extra=4).fit(df, y)
    df_inter = inter.transform(df)
    assert len(df_inter) == 80
    assert len(df_inter.columns) >= len(df.columns)
