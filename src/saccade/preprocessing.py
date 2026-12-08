"""Tabular and target preprocessing: PLE, Rank-Gauss, oblique interactions, and target normalization.

References
----------
- Y. Gorishniy, I. Rubachev, A. Babenko, "On Embeddings for Numerical Features in
  Tabular Deep Learning" (Piecewise Linear Encoding / PLE), NeurIPS 2022.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.preprocessing import QuantileTransformer


def ensure_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Convert an array-like or DataFrame into a clean index-reset :class:`pandas.DataFrame`."""
    if isinstance(X, pd.DataFrame):
        return X.reset_index(drop=True)
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr[:, None]
    return pd.DataFrame(arr, columns=[f"f{i}" for i in range(arr.shape[1])])


def infer_column_types(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    text_cols: list[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Infer numeric, categorical, and free-text columns from a DataFrame.

    String/object columns with median length >= 40 characters are classified as free text
    unless explicitly assigned by the caller.
    """
    explicit = set(numeric_cols or []) | set(categorical_cols or []) | set(text_cols or [])
    num = list(numeric_cols) if numeric_cols is not None else []
    cat = list(categorical_cols) if categorical_cols is not None else []
    txt = list(text_cols) if text_cols is not None else []

    for col in df.columns:
        if col in explicit:
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            if numeric_cols is None:
                num.append(col)
        else:
            s = df[col].dropna().astype(str)
            med_len = float(s.str.len().median()) if len(s) > 0 else 0.0
            if text_cols is None and med_len >= 40.0:
                txt.append(col)
            elif categorical_cols is None:
                cat.append(col)

    return num, cat, txt


@dataclass
class TargetNormalizer:
    """Robust regression target normalizer with automatic ``log1p`` detection for skewed positive targets."""

    use_log1p: bool
    center: float
    scale: float
    raw_iqr: float

    @classmethod
    def fit(cls, y_train: np.ndarray, log_target: str | bool = "auto") -> "TargetNormalizer":
        y = np.asarray(y_train, dtype=np.float64)
        if log_target == "auto":
            is_positive = bool(np.all(y > 0.0))
            p05 = float(np.percentile(y, 5))
            p95 = float(np.percentile(y, 95))
            sk = float(skew(y)) if len(y) >= 3 else 0.0
            use_log1p = is_positive and (sk > 1.0 or (p95 / max(p05, 1e-12)) > 10.0)
        else:
            use_log1p = bool(log_target)

        y_t = np.log1p(y) if use_log1p else y
        center = float(np.median(y_t))
        iqr = float(np.percentile(y_t, 75) - np.percentile(y_t, 25))
        if iqr > 1e-8:
            scale = iqr / 1.3489795
        else:
            std = float(np.std(y_t))
            scale = std if std > 1e-8 else 1.0

        raw_iqr = float(np.percentile(y, 75) - np.percentile(y, 25))
        if raw_iqr <= 1e-8:
            raw_std = float(np.std(y))
            raw_iqr = raw_std if raw_std > 1e-8 else 1.0

        return cls(use_log1p=use_log1p, center=center, scale=scale, raw_iqr=raw_iqr)

    def transform(self, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64)
        y_t = np.log1p(np.maximum(arr, -1.0 + 1e-12)) if self.use_log1p else arr
        return (y_t - self.center) / self.scale

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float64)
        y_t = arr * self.scale + self.center
        if self.use_log1p:
            return np.expm1(np.clip(y_t, -20.0, 20.0))
        return y_t

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TargetNormalizer":
        return cls(
            use_log1p=bool(data["use_log1p"]),
            center=float(data["center"]),
            scale=float(data["scale"]),
            raw_iqr=float(data.get("raw_iqr", 1.0)),
        )


class PLETabularPreprocessor:
    """Piecewise Linear Embeddings (PLE), Rank-Gauss, Robust-Z, signed-log, and categorical vocab encoder.

    Categorical log-frequencies are normalized using ``log1p(n_train)`` recorded during :meth:`fit`,
    ensuring zero covariate shift across inference batch sizes.
    """

    def __init__(self, num_cols: list[str], cat_cols: list[str], n_bins: int = 24):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.n_bins = int(n_bins)

        self.num_medians_: dict[str, float] = {}
        self.num_iqrs_: dict[str, float] = {}
        self.slog_means_: dict[str, float] = {}
        self.slog_stds_: dict[str, float] = {}
        self.ple_edges_: dict[str, np.ndarray] = {}
        self.ple_dims_: list[int] = []
        self.ple_dim_: int = 0
        self.qt_: QuantileTransformer | None = None
        self.cat_vocabs_: dict[str, dict[str, int]] = {}
        self.cat_log_freqs_: dict[str, dict[str, float]] = {}
        self.cat_cardinalities_: list[int] = []
        self.n_train_: int = 1000

    def fit(self, df: pd.DataFrame) -> "PLETabularPreprocessor":
        self.n_train_ = int(len(df))
        num_raw_list: list[np.ndarray] = []
        self.ple_dim_ = 0
        self.ple_dims_ = []

        for col in self.num_cols:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            med = float(np.median(finite)) if len(finite) > 0 else 0.0
            q25 = float(np.percentile(finite, 25)) if len(finite) > 0 else 0.0
            q75 = float(np.percentile(finite, 75)) if len(finite) > 0 else 1.0
            iqr = q75 - q25
            if iqr < 1e-6:
                iqr = float(np.std(finite)) if len(finite) > 0 else 1.0
            if iqr < 1e-6:
                iqr = 1.0
            self.num_medians_[col] = med
            self.num_iqrs_[col] = iqr

            filled = np.where(np.isfinite(vals), vals, med)
            num_raw_list.append(filled)

            slog = np.sign(filled) * np.log1p(np.abs(filled))
            self.slog_means_[col] = float(np.mean(slog))
            self.slog_stds_[col] = max(float(np.std(slog)), 1e-6)

            qs = np.linspace(0.0, 1.0, self.n_bins + 1)
            edges = np.unique(np.quantile(filled, qs))
            nz = filled[filled != 0.0]
            if len(edges) < 10 and len(nz) > 20:
                nz_edges = np.quantile(nz, np.linspace(0.0, 1.0, 17))
                edges = np.unique(np.concatenate([edges, nz_edges]))
            if len(edges) < 2:
                edges = np.array([med - 1.0, med + 1.0], dtype=np.float64)
            self.ple_edges_[col] = edges.astype(np.float32)
            d_col = len(edges) - 1
            self.ple_dims_.append(d_col)
            self.ple_dim_ += d_col

        if self.num_cols:
            x_num = np.stack(num_raw_list, axis=1)
            n_q = min(1000, max(10, len(df)))
            self.qt_ = QuantileTransformer(
                n_quantiles=n_q,
                output_distribution="normal",
                random_state=42,
            )
            self.qt_.fit(x_num)
        else:
            self.qt_ = None

        self.cat_cardinalities_ = []
        for col in self.cat_cols:
            s = df[col].astype("object")
            mask_na = s.isna()
            strs = s.astype(str).where(~mask_na, "__NA__")
            vc = strs.value_counts()
            vocab: dict[str, int] = {"__NA__": 0}
            log_freq: dict[str, float] = {"__NA__": 0.0}
            idx = 1
            for k, cnt in vc.items():
                if k == "__NA__":
                    log_freq["__NA__"] = float(np.log1p(cnt))
                    continue
                vocab[str(k)] = idx
                log_freq[str(k)] = float(np.log1p(cnt))
                idx += 1
            self.cat_vocabs_[col] = vocab
            self.cat_log_freqs_[col] = log_freq
            self.cat_cardinalities_.append(idx + 1)

        return self

    def transform(self, df: pd.DataFrame) -> dict[str, Any]:
        n = len(df)
        ple_parts: list[np.ndarray] = []
        if self.num_cols:
            num_filled = np.zeros((n, len(self.num_cols)), dtype=np.float32)
            num_rz = np.zeros((n, len(self.num_cols)), dtype=np.float32)
            num_slog = np.zeros((n, len(self.num_cols)), dtype=np.float32)
            num_na = np.zeros((n, len(self.num_cols)), dtype=np.float32)
            for j, col in enumerate(self.num_cols):
                vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
                is_na = ~np.isfinite(vals)
                med = self.num_medians_[col]
                iqr = self.num_iqrs_[col]
                filled = np.where(is_na, med, vals)
                num_filled[:, j] = filled.astype(np.float32)
                num_rz[:, j] = np.clip((filled - med) / iqr, -8.0, 8.0).astype(np.float32)
                slog = np.sign(filled) * np.log1p(np.abs(filled))
                num_slog[:, j] = np.clip(
                    (slog - self.slog_means_[col]) / self.slog_stds_[col], -6.0, 6.0
                ).astype(np.float32)
                num_na[:, j] = is_na.astype(np.float32)

                edges = self.ple_edges_[col]
                left = edges[:-1][None, :]
                width = np.maximum(edges[1:] - edges[:-1], 1e-6)[None, :]
                ple = np.clip((filled[:, None] - left) / width, 0.0, 1.0).astype(np.float32)
                ple_parts.append(ple)

            x_ple = np.concatenate(ple_parts, axis=1)
            assert self.qt_ is not None
            x_rg = np.clip(self.qt_.transform(num_filled), -5.0, 5.0).astype(np.float32)
            x_rz = np.concatenate([num_rz, num_slog, num_na], axis=1)
        else:
            x_ple = np.zeros((n, 0), dtype=np.float32)
            x_rg = np.zeros((n, 0), dtype=np.float32)
            x_rz = np.zeros((n, 0), dtype=np.float32)

        if self.cat_cols:
            x_cat = np.zeros((n, len(self.cat_cols)), dtype=np.int64)
            x_cat_freq = np.zeros((n, len(self.cat_cols)), dtype=np.float32)
            for j, col in enumerate(self.cat_cols):
                s = df[col].astype("object")
                mask_na = s.isna()
                strs = s.astype(str).where(~mask_na, "__NA__").tolist()
                vocab = self.cat_vocabs_[col]
                lf = self.cat_log_freqs_[col]
                oov_id = self.cat_cardinalities_[j] - 1
                x_cat[:, j] = [vocab.get(v, oov_id) for v in strs]
                x_cat_freq[:, j] = [lf.get(v, 0.0) for v in strs]
            x_cat_freq = x_cat_freq / max(1.0, float(np.log1p(max(10, self.n_train_))))
            x_rz = np.concatenate([x_rz, x_cat_freq], axis=1) if x_rz.shape[1] > 0 else x_cat_freq
        else:
            x_cat = np.zeros((n, 0), dtype=np.int64)

        return {
            "x_ple": x_ple,
            "ple_list": ple_parts,
            "x_rg": x_rg,
            "x_rz": x_rz,
            "x_cat": x_cat,
        }

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "num_cols": self.num_cols,
            "cat_cols": self.cat_cols,
            "n_bins": self.n_bins,
            "num_medians": self.num_medians_,
            "num_iqrs": self.num_iqrs_,
            "slog_means": self.slog_means_,
            "slog_stds": self.slog_stds_,
            "ple_edges": {k: v.tolist() for k, v in self.ple_edges_.items()},
            "ple_dims": self.ple_dims_,
            "ple_dim": self.ple_dim_,
            "qt": self.qt_,
            "cat_vocabs": self.cat_vocabs_,
            "cat_log_freqs": self.cat_log_freqs_,
            "cat_cardinalities": self.cat_cardinalities_,
            "n_train": self.n_train_,
        }

    @classmethod
    def from_state_dict(cls, d: dict[str, Any]) -> "PLETabularPreprocessor":
        obj = cls(d["num_cols"], d["cat_cols"], n_bins=d["n_bins"])
        obj.num_medians_ = d["num_medians"]
        obj.num_iqrs_ = d["num_iqrs"]
        obj.slog_means_ = d["slog_means"]
        obj.slog_stds_ = d["slog_stds"]
        obj.ple_edges_ = {k: np.array(v, dtype=np.float32) for k, v in d["ple_edges"].items()}
        obj.ple_dims_ = list(d["ple_dims"])
        obj.ple_dim_ = int(d["ple_dim"])
        obj.qt_ = d["qt"]
        obj.cat_vocabs_ = d["cat_vocabs"]
        obj.cat_log_freqs_ = d["cat_log_freqs"]
        obj.cat_cardinalities_ = d["cat_cardinalities"]
        obj.n_train_ = int(d.get("n_train", 1000))
        return obj


class NumericInteractionTransformer:
    """Domain-agnostic oblique (``z_i ± z_j``), log-ratio (``slog_i - slog_j``), and product features.

    Candidate interactions are ranked strictly on the training split via absolute correlation
    with the target (zero validation leakage).
    """

    def __init__(self, num_cols: list[str], max_extra: int = 24):
        self.num_cols = list(num_cols)
        self.max_extra = int(max_extra)
        self.stats_: dict[str, tuple[float, float, float]] = {}
        self.selected_: list[tuple[str, int, int, str]] = []

    def fit(self, df_tr: pd.DataFrame, y_tr: np.ndarray) -> "NumericInteractionTransformer":
        if len(self.num_cols) < 2:
            return self
        z_tr: dict[str, np.ndarray] = {}
        sl_tr: dict[str, np.ndarray] = {}
        for c in self.num_cols:
            vt = pd.to_numeric(df_tr[c], errors="coerce").to_numpy(dtype=np.float64)
            med = float(np.nanmedian(vt)) if np.any(np.isfinite(vt)) else 0.0
            vt = np.where(np.isfinite(vt), vt, med)
            mu = float(vt.mean())
            sd = max(float(vt.std()), 1e-6)
            self.stats_[c] = (med, mu, sd)
            z_tr[c] = (vt - mu) / sd
            sl_tr[c] = np.sign(vt) * np.log1p(np.abs(vt))

        yv = y_tr.astype(np.float64)
        yv = (yv - yv.mean()) / max(float(yv.std()), 1e-6)
        cands: list[tuple[float, str, int, int, str]] = []
        for i in range(len(self.num_cols)):
            for j in range(i + 1, len(self.num_cols)):
                ci, cj = self.num_cols[i], self.num_cols[j]
                for kind, ftr in [
                    ("sum", z_tr[ci] + z_tr[cj]),
                    ("dif", z_tr[ci] - z_tr[cj]),
                    ("lrat", sl_tr[ci] - sl_tr[cj]),
                    ("mul", z_tr[ci] * z_tr[cj]),
                ]:
                    s = float(ftr.std())
                    if s < 1e-6:
                        continue
                    corr = abs(float(np.mean(((ftr - ftr.mean()) / s) * yv)))
                    cands.append((corr, kind, i, j, f"__int_{kind}_{i}_{j}"))
        cands.sort(key=lambda x: x[0], reverse=True)
        self.selected_ = [(k, i, j, nm) for _, k, i, j, nm in cands[: self.max_extra]]
        return self

    @property
    def out_num_cols(self) -> list[str]:
        return list(self.num_cols) + [nm for _, _, _, nm in self.selected_]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.selected_:
            return df
        out = df.copy()
        z_map: dict[str, np.ndarray] = {}
        sl_map: dict[str, np.ndarray] = {}
        for c in self.num_cols:
            med, mu, sd = self.stats_[c]
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
            v = np.where(np.isfinite(v), v, med)
            z_map[c] = (v - mu) / sd
            sl_map[c] = np.sign(v) * np.log1p(np.abs(v))
        for kind, i, j, nm in self.selected_:
            ci, cj = self.num_cols[i], self.num_cols[j]
            if kind == "sum":
                arr = z_map[ci] + z_map[cj]
            elif kind == "dif":
                arr = z_map[ci] - z_map[cj]
            elif kind == "lrat":
                arr = sl_map[ci] - sl_map[cj]
            else:
                arr = z_map[ci] * z_map[cj]
            out[nm] = arr.astype(np.float32)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_cols": self.num_cols,
            "max_extra": self.max_extra,
            "stats": {k: list(v) for k, v in self.stats_.items()},
            "selected": [list(t) for t in self.selected_],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "NumericInteractionTransformer":
        obj = cls(d["num_cols"], max_extra=d["max_extra"])
        obj.stats_ = {k: (float(v[0]), float(v[1]), float(v[2])) for k, v in d["stats"].items()}
        obj.selected_ = [(str(t[0]), int(t[1]), int(t[2]), str(t[3])) for t in d["selected"]]
        return obj


class FusionTabularPreprocessor:
    """Compact numeric + categorical encoder for :class:`~saccade.models.backbone.GatedTabularLLMHead`."""

    def __init__(self, num_cols: list[str], cat_cols: list[str]):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.num_stats: dict[str, dict[str, float]] = {}
        self.cat_vocabs: dict[str, dict[str, int]] = {}
        self.cat_cardinalities: list[int] = []
        self.n_num_feats: int = len(self.num_cols) * 2

    def fit(self, df: pd.DataFrame) -> "FusionTabularPreprocessor":
        self.num_stats = {}
        for col in self.num_cols:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            med = float(np.median(finite)) if len(finite) > 0 else 0.0
            iqr = float(np.percentile(finite, 75) - np.percentile(finite, 25)) if len(finite) > 0 else 1.0
            scale = (iqr / 1.3489795) if iqr > 1e-6 else (float(np.std(finite)) if len(finite) > 0 else 1.0)
            if scale <= 1e-6:
                scale = 1.0
            self.num_stats[col] = {"median": med, "scale": scale}

        self.cat_vocabs = {}
        self.cat_cardinalities = []
        for col in self.cat_cols:
            vals = sorted(df[col].dropna().astype(str).unique().tolist())
            vocab = {"__MISSING__": 0}
            for i, v in enumerate(vals, start=1):
                vocab[v] = i
            self.cat_vocabs[col] = vocab
            self.cat_cardinalities.append(len(vocab) + 1)
        self.n_num_feats = len(self.num_cols) * 2
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n = len(df)
        x_num = np.zeros((n, self.n_num_feats), dtype=np.float32)
        for j, col in enumerate(self.num_cols):
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            is_na = ~np.isfinite(vals)
            st = self.num_stats[col]
            filled = np.where(is_na, st["median"], vals)
            x_num[:, j] = np.clip((filled - st["median"]) / st["scale"], -8.0, 8.0).astype(np.float32)
            x_num[:, len(self.num_cols) + j] = is_na.astype(np.float32)

        x_cat = np.zeros((n, len(self.cat_cols)), dtype=np.int64)
        for j, col in enumerate(self.cat_cols):
            vocab = self.cat_vocabs[col]
            oov = self.cat_cardinalities[j] - 1
            s = df[col].astype("object")
            strs = s.astype(str).where(~s.isna(), "__MISSING__").tolist()
            x_cat[:, j] = [vocab.get(v, oov) for v in strs]
        return x_num, x_cat

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_cols": self.num_cols,
            "cat_cols": self.cat_cols,
            "num_stats": self.num_stats,
            "cat_vocabs": self.cat_vocabs,
            "cat_cardinalities": self.cat_cardinalities,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FusionTabularPreprocessor":
        obj = cls(d["num_cols"], d["cat_cols"])
        obj.num_stats = d["num_stats"]
        obj.cat_vocabs = d["cat_vocabs"]
        obj.cat_cardinalities = list(d["cat_cardinalities"])
        obj.n_num_feats = len(obj.num_cols) * 2
        return obj


class CategoricalTEOHEEncoder:
    """Leak-free OOF smoothed Bayesian target encoding + low-cardinality one-hot encoder.

    Safe for pandas ``Categorical`` dtypes, unseen categories, and both binary/multi-class
    classification and regression tasks.
    """

    def __init__(
        self,
        cat_cols: list[str],
        *,
        task: str = "classification",
        n_classes: int = 2,
        m_smooth: float = 10.0,
        max_ohe_card: int = 16,
    ) -> None:
        self.cat_cols = list(cat_cols)
        self.task = task
        self.n_classes = int(n_classes)
        self.m_smooth = float(m_smooth)
        self.max_ohe_card = int(max_ohe_card)
        self.full_encs_: dict[str, dict[str, np.ndarray]] = {}
        self.prior_default_: np.ndarray = np.zeros(1, dtype=np.float32)
        self.low_cats_: list[str] = []
        self.ohe_: Any = None
        self.scaler_: Any = None
        self.out_dim_: int = 0

    def _raw_transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.cat_cols:
            return np.zeros((len(df), 0), dtype=np.float32)
        parts: list[np.ndarray] = []
        for c in self.cat_cols:
            s = df[c].astype("object").fillna("__NA__").astype(str).to_numpy()
            fmap = self.full_encs_.get(c, {})
            parts.append(np.stack([fmap.get(v, self.prior_default_) for v in s], axis=0))
        if self.low_cats_ and self.ohe_ is not None:
            cat_df = df[self.low_cats_].astype("object").fillna("__NA__").astype(str)
            parts.append(self.ohe_.transform(cat_df).astype(np.float32))
        return np.hstack(parts).astype(np.float32)

    def fit_transform(self, df_tr: pd.DataFrame, y_tr: np.ndarray, *, seed: int = 42) -> np.ndarray:
        """Fit full-data encodings and return strictly out-of-fold standardized features."""
        from sklearn.model_selection import KFold, StratifiedKFold
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        if not self.cat_cols:
            self.out_dim_ = 0
            return np.zeros((len(df_tr), 0), dtype=np.float32)

        parts: list[np.ndarray] = []
        self.full_encs_ = {}
        if self.task == "classification":
            y_int = np.asarray(y_tr, dtype=np.int64)
            priors = np.bincount(y_int, minlength=self.n_classes).astype(np.float64)
            priors = priors / max(1.0, float(priors.sum()))
            prior_vec = priors[1:2] if self.n_classes == 2 else priors
            te_dim = 1 if self.n_classes == 2 else self.n_classes
            min_cls = int(np.bincount(y_int).min())
            sp = list(
                StratifiedKFold(
                    n_splits=max(2, min(5, min_cls)), shuffle=True, random_state=seed
                ).split(df_tr, y_int)
            )
            for c in self.cat_cols:
                s = df_tr[c].astype("object").fillna("__NA__").astype(str).to_numpy()
                oof = np.zeros((len(df_tr), te_dim), dtype=np.float32)
                for ti, vi in sp:
                    y_ti, s_ti = y_int[ti], s[ti]
                    emap: dict[str, np.ndarray] = {}
                    for val in np.unique(s_ti):
                        mask = s_ti == val
                        cnt = float(mask.sum())
                        if self.n_classes == 2:
                            rate = (float((y_ti[mask] == 1).sum()) + self.m_smooth * prior_vec[0]) / (
                                cnt + self.m_smooth
                            )
                            emap[val] = np.array([rate], dtype=np.float32)
                        else:
                            cnts = np.bincount(y_ti[mask], minlength=self.n_classes).astype(np.float64)
                            emap[val] = ((cnts + self.m_smooth * priors) / (cnt + self.m_smooth)).astype(
                                np.float32
                            )
                    for idx_v in vi:
                        oof[idx_v] = emap.get(s[idx_v], prior_vec.astype(np.float32))
                parts.append(oof)
                fmap: dict[str, np.ndarray] = {}
                for val in np.unique(s):
                    mask = s == val
                    cnt = float(mask.sum())
                    if self.n_classes == 2:
                        rate = (float((y_int[mask] == 1).sum()) + self.m_smooth * prior_vec[0]) / (
                            cnt + self.m_smooth
                        )
                        fmap[str(val)] = np.array([rate], dtype=np.float32)
                    else:
                        cnts = np.bincount(y_int[mask], minlength=self.n_classes).astype(np.float64)
                        fmap[str(val)] = ((cnts + self.m_smooth * priors) / (cnt + self.m_smooth)).astype(
                            np.float32
                        )
                self.full_encs_[c] = fmap
            self.prior_default_ = prior_vec.astype(np.float32)
        else:
            y_f = np.asarray(y_tr, dtype=np.float32)
            g_mean = float(np.mean(y_f))
            sp = list(
                KFold(
                    n_splits=max(2, min(5, len(df_tr) // 10)), shuffle=True, random_state=seed
                ).split(df_tr)
            )
            for c in self.cat_cols:
                s = df_tr[c].astype("object").fillna("__NA__").astype(str).to_numpy()
                oof_r = np.full((len(df_tr), 1), g_mean, dtype=np.float32)
                for ti, vi in sp:
                    grp = pd.DataFrame({"k": s[ti], "y": y_f[ti]}).groupby("k")["y"].agg(["count", "mean"])
                    emap_r = (
                        (grp["count"] * grp["mean"] + self.m_smooth * g_mean)
                        / (grp["count"] + self.m_smooth)
                    ).to_dict()
                    oof_r[vi, 0] = [emap_r.get(v, g_mean) for v in s[vi]]
                parts.append(oof_r)
                grp_all = pd.DataFrame({"k": s, "y": y_f}).groupby("k")["y"].agg(["count", "mean"])
                fmap_r = (
                    (grp_all["count"] * grp_all["mean"] + self.m_smooth * g_mean)
                    / (grp_all["count"] + self.m_smooth)
                ).to_dict()
                self.full_encs_[c] = {
                    str(k): np.array([float(v)], dtype=np.float32) for k, v in fmap_r.items()
                }
            self.prior_default_ = np.array([g_mean], dtype=np.float32)

        self.low_cats_ = [c for c in self.cat_cols if df_tr[c].nunique(dropna=False) <= self.max_ohe_card]
        if self.low_cats_:
            self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            cat_df = df_tr[self.low_cats_].astype("object").fillna("__NA__").astype(str)
            parts.append(self.ohe_.fit_transform(cat_df).astype(np.float32))

        x_raw = np.hstack(parts).astype(np.float32)
        self.scaler_ = StandardScaler().fit(x_raw)
        self.out_dim_ = int(x_raw.shape[1])
        return np.clip(self.scaler_.transform(x_raw), -6.0, 6.0).astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using full-data encodings and fitted scaler."""
        if not self.cat_cols or self.out_dim_ == 0:
            return np.zeros((len(df), 0), dtype=np.float32)
        x_raw = self._raw_transform(df)
        assert self.scaler_ is not None
        return np.clip(self.scaler_.transform(x_raw), -6.0, 6.0).astype(np.float32)
