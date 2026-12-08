"""Unified baseline runners for XGBoost, TabPFN (v2), TabICL, and AutoGluon."""

from __future__ import annotations

import shutil
import tempfile
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from saccade.metrics import compute_classification_metrics, compute_regression_metrics
from saccade.preprocessing import infer_column_types

QUANTILE_LEVELS: list[float] = [0.05, 0.25, 0.50, 0.75, 0.95]


def _build_dense_preprocessor(
    df: pd.DataFrame,
    *,
    num_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    text_cols: list[str] | None = None,
    ordinal_cats: bool = False,
    svd_components: int = 32,
    random_state: int = 42,
) -> ColumnTransformer:
    """Build a leak-free numeric + categorical + TF-IDF/SVD text preprocessor."""
    n_cols, c_cols, t_cols = infer_column_types(
        df, numeric_cols=num_cols, categorical_cols=cat_cols, text_cols=text_cols
    )
    transformers: list[tuple[str, Any, Any]] = []
    if n_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), n_cols))
    if c_cols:
        cat_enc: Any = (
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            if ordinal_cats
            else OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        )
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("enc", cat_enc),
                    ]
                ),
                c_cols,
            )
        )
    for idx, tcol in enumerate(t_cols):
        transformers.append(
            (
                f"text_{idx}",
                Pipeline(
                    [
                        (
                            "tfidf",
                            TfidfVectorizer(
                                max_features=3000,
                                ngram_range=(1, 2),
                                min_df=2,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "svd",
                            TruncatedSVD(
                                n_components=min(svd_components, max(2, len(df) // 10)),
                                random_state=random_state,
                            ),
                        ),
                    ]
                ),
                tcol,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def _clean_text_cols(df: pd.DataFrame, text_cols: list[str] | None) -> pd.DataFrame:
    out = df.copy()
    for col in text_cols or []:
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str)
    return out


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------


def run_xgboost_classification(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    *,
    num_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    text_cols: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, float]:
    """Fit a tuned XGBoost classifier with early stopping (+ TF-IDF/SVD for text)."""
    import xgboost as xgb

    X_train = _clean_text_cols(X_train, text_cols)
    X_test = _clean_text_cols(X_test, text_cols)
    prep = _build_dense_preprocessor(
        X_train, num_cols=num_cols, cat_cols=cat_cols, text_cols=text_cols, random_state=random_state
    )
    X_tr_sub, X_va_sub, y_tr_sub, y_va_sub = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=random_state
    )
    X_tr_m = prep.fit_transform(X_tr_sub)
    X_va_m = prep.transform(X_va_sub)
    X_te_m = prep.transform(X_test)

    n_classes = int(len(np.unique(y_train)))
    model = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        early_stopping_rounds=40,
        eval_metric="logloss" if n_classes == 2 else "mlogloss",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_tr_m, y_tr_sub, eval_set=[(X_va_m, y_va_sub)], verbose=False)
    proba = model.predict_proba(X_te_m)
    return compute_classification_metrics(proba, y_test)


def run_xgboost_regression(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    *,
    num_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    text_cols: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, float]:
    """Fit tuned point + 5-quantile XGBoost regressors (+ TF-IDF/SVD for text)."""
    import xgboost as xgb

    X_train = _clean_text_cols(X_train, text_cols)
    X_test = _clean_text_cols(X_test, text_cols)
    prep = _build_dense_preprocessor(
        X_train, num_cols=num_cols, cat_cols=cat_cols, text_cols=text_cols, random_state=random_state
    )
    X_tr_sub, X_va_sub, y_tr_sub, y_va_sub = train_test_split(
        X_train, y_train, test_size=0.15, random_state=random_state
    )
    X_tr_m = prep.fit_transform(X_tr_sub)
    X_va_m = prep.transform(X_va_sub)
    X_te_m = prep.transform(X_test)

    point_model = xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        early_stopping_rounds=40,
        random_state=random_state,
        n_jobs=-1,
    )
    point_model.fit(X_tr_m, y_tr_sub, eval_set=[(X_va_m, y_va_sub)], verbose=False)
    y_pred = point_model.predict(X_te_m)

    q_cols: list[np.ndarray] = []
    for q in QUANTILE_LEVELS:
        q_model = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            n_estimators=600,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=30,
            random_state=random_state,
            n_jobs=-1,
        )
        q_model.fit(X_tr_m, y_tr_sub, eval_set=[(X_va_m, y_va_sub)], verbose=False)
        q_cols.append(q_model.predict(X_te_m))

    q_mat = np.maximum.accumulate(np.column_stack(q_cols), axis=1)
    return compute_regression_metrics(y_test, y_pred, q_mat)


# ---------------------------------------------------------------------------
# TabPFN (open-weights v2)
# ---------------------------------------------------------------------------


def run_tabpfn_classification(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    *,
    num_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    text_cols: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, float]:
    """Run open-weights TabPFN v2 classifier (+ TF-IDF/SVD for text columns)."""
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    X_train = _clean_text_cols(X_train, text_cols)
    X_test = _clean_text_cols(X_test, text_cols)
    prep = _build_dense_preprocessor(
        X_train,
        num_cols=num_cols,
        cat_cols=cat_cols,
        text_cols=text_cols,
        ordinal_cats=True,
        random_state=random_state,
    )
    X_tr_m = prep.fit_transform(X_train)
    X_te_m = prep.transform(X_test)

    clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2, random_state=random_state)
    clf.fit(X_tr_m, y_train)
    proba = clf.predict_proba(X_te_m)
    return compute_classification_metrics(proba, y_test)


def run_tabpfn_regression(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    *,
    num_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    text_cols: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, float]:
    """Run open-weights TabPFN v2 regressor with native quantile predictions."""
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    X_train = _clean_text_cols(X_train, text_cols)
    X_test = _clean_text_cols(X_test, text_cols)
    prep = _build_dense_preprocessor(
        X_train,
        num_cols=num_cols,
        cat_cols=cat_cols,
        text_cols=text_cols,
        ordinal_cats=True,
        random_state=random_state,
    )
    X_tr_m = prep.fit_transform(X_train)
    X_te_m = prep.transform(X_test)

    reg = TabPFNRegressor.create_default_for_version(ModelVersion.V2, random_state=random_state)
    reg.fit(X_tr_m, y_train)
    y_pred = np.asarray(reg.predict(X_te_m), dtype=np.float64)
    q_list = reg.predict(X_te_m, output_type="quantiles", quantiles=QUANTILE_LEVELS)
    q_mat = np.column_stack([np.asarray(q, dtype=np.float64) for q in q_list])
    q_mat = np.maximum.accumulate(q_mat, axis=1)
    return compute_regression_metrics(y_test, y_pred, q_mat)


# ---------------------------------------------------------------------------
# TabICL
# ---------------------------------------------------------------------------


def run_tabicl_classification(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    *,
    num_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    text_cols: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, float]:
    """Run TabICL classifier (+ TF-IDF/SVD for text columns)."""
    from tabicl import TabICLClassifier

    X_train = _clean_text_cols(X_train, text_cols)
    X_test = _clean_text_cols(X_test, text_cols)
    prep = _build_dense_preprocessor(
        X_train,
        num_cols=num_cols,
        cat_cols=cat_cols,
        text_cols=text_cols,
        ordinal_cats=True,
        random_state=random_state,
    )
    X_tr_m = prep.fit_transform(X_train)
    X_te_m = prep.transform(X_test)

    clf = TabICLClassifier(random_state=random_state)
    clf.fit(X_tr_m, y_train)
    proba = clf.predict_proba(X_te_m)
    return compute_classification_metrics(proba, y_test)


def run_tabicl_regression(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    *,
    num_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    text_cols: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, float]:
    """Run TabICL regressor with native quantile predictions."""
    from tabicl import TabICLRegressor

    X_train = _clean_text_cols(X_train, text_cols)
    X_test = _clean_text_cols(X_test, text_cols)
    prep = _build_dense_preprocessor(
        X_train,
        num_cols=num_cols,
        cat_cols=cat_cols,
        text_cols=text_cols,
        ordinal_cats=True,
        random_state=random_state,
    )
    X_tr_m = prep.fit_transform(X_train)
    X_te_m = prep.transform(X_test)

    reg = TabICLRegressor(random_state=random_state)
    reg.fit(X_tr_m, y_train)
    res = reg.predict(X_te_m, output_type=["mean", "quantiles"], alphas=QUANTILE_LEVELS)
    y_pred = np.asarray(res["mean"], dtype=np.float64)
    q_mat = np.maximum.accumulate(np.asarray(res["quantiles"], dtype=np.float64), axis=1)
    return compute_regression_metrics(y_test, y_pred, q_mat)


# ---------------------------------------------------------------------------
# AutoGluon Tabular
# ---------------------------------------------------------------------------


def run_autogluon_classification(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    *,
    time_limit: int = 60,
    random_state: int = 42,
) -> dict[str, float]:
    """Run AutoGluon TabularPredictor for classification (native tabular + text handling)."""
    from autogluon.tabular import TabularPredictor

    tmp_dir = tempfile.mkdtemp(prefix="ag_cls_")
    try:
        train_df = X_train.copy()
        train_df["__target__"] = y_train
        n_classes = int(len(np.unique(y_train)))
        predictor = TabularPredictor(
            label="__target__",
            problem_type="binary" if n_classes == 2 else "multiclass",
            eval_metric="log_loss",
            path=tmp_dir,
            verbosity=0,
        )
        predictor.fit(
            train_df,
            presets="medium_quality",
            time_limit=time_limit,
        )
        proba_df = predictor.predict_proba(X_test)
        classes = sorted(np.unique(y_train))
        proba = proba_df[classes].to_numpy(dtype=np.float64)
        return compute_classification_metrics(proba, y_test)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_autogluon_regression(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    *,
    time_limit: int = 60,
    random_state: int = 42,
) -> dict[str, float]:
    """Run AutoGluon TabularPredictor for point + 5-quantile regression."""
    from autogluon.tabular import TabularPredictor

    tmp_point = tempfile.mkdtemp(prefix="ag_reg_")
    tmp_quant = tempfile.mkdtemp(prefix="ag_qreg_")
    try:
        train_df = X_train.copy()
        train_df["__target__"] = y_train

        point_pred = TabularPredictor(
            label="__target__",
            problem_type="regression",
            eval_metric="root_mean_squared_error",
            path=tmp_point,
            verbosity=0,
        )
        point_pred.fit(train_df, presets="medium_quality", time_limit=time_limit)
        y_pred = point_pred.predict(X_test).to_numpy(dtype=np.float64)

        q_pred = TabularPredictor(
            label="__target__",
            problem_type="quantile",
            quantile_levels=QUANTILE_LEVELS,
            path=tmp_quant,
            verbosity=0,
        )
        q_pred.fit(train_df, presets="medium_quality", time_limit=max(20, time_limit // 2))
        q_df = q_pred.predict(X_test)
        q_mat = np.maximum.accumulate(q_df[QUANTILE_LEVELS].to_numpy(dtype=np.float64), axis=1)
        return compute_regression_metrics(y_test, y_pred, q_mat)
    finally:
        shutil.rmtree(tmp_point, ignore_errors=True)
        shutil.rmtree(tmp_quant, ignore_errors=True)
