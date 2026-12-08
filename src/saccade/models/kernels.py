"""Pure-continuous Gaussian Process and Kernel/Ridge heads for tabular regression and classification.

References
----------
- C. E. Rasmussen, C. K. I. Williams, "Gaussian Processes for Machine Learning",
  MIT Press, 2006.
- Y. Gorishniy, I. Rubachev, A. Babenko, "On Embeddings for Numerical Features in
  Tabular Deep Learning", NeurIPS 2022.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import norm as sp_norm
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..preprocessing import CategoricalTEOHEEncoder, PLETabularPreprocessor
from ..quantiles import QUANTILES_9


def _matern32_kernel(
    x1: torch.Tensor,
    x2: torch.Tensor,
    log_ls: torch.Tensor,
    log_sf: torch.Tensor,
) -> torch.Tensor:
    ls = torch.exp(log_ls.clamp(-4.0, 4.0))
    sf2 = torch.exp(2.0 * log_sf.clamp(-3.0, 3.0))
    d = torch.cdist(x1 / ls, x2 / ls, p=2.0).clamp(min=1e-6)
    s3d = math.sqrt(3.0) * d
    return sf2 * (1.0 + s3d) * torch.exp(-s3d)


class MultiScaleARDGP:
    """Exact PyTorch Multi-Scale Matérn-3/2 + Matérn-1/2 ARD Gaussian Process.

    Learns per-feature Automatic Relevance Determination (ARD) lengthscales via exact marginal
    log-likelihood and outputs both posterior means and analytic 9-quantile intervals.
    """

    def __init__(self, num_cols: list[str], max_points: int = 2500):
        self.num_cols = list(num_cols)
        self.max_points = int(max_points)
        self.medians_: list[float] = []
        self.scaler_: StandardScaler | None = None
        self.x_train_: np.ndarray | None = None
        self.L_: np.ndarray | None = None
        self.alpha_: np.ndarray | None = None
        self.log_ls1_: np.ndarray | None = None
        self.log_sf1_: float = 0.0
        self.log_ls2_: np.ndarray | None = None
        self.log_sf2_: float = -0.5
        self.log_sn_: float = -1.5

    def _extract_raw(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        cols = []
        if fit:
            self.medians_ = []
        for idx, c in enumerate(self.num_cols):
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
            if fit:
                med = float(np.nanmedian(v)) if np.any(np.isfinite(v)) else 0.0
                self.medians_.append(med)
            else:
                med = self.medians_[idx]
            cols.append(np.where(np.isfinite(v), v, med))
        return np.stack(cols, axis=1).astype(np.float32)

    @staticmethod
    def _kernel(
        a: torch.Tensor,
        b: torch.Tensor,
        log_ls1: torch.Tensor,
        log_sf1: torch.Tensor,
        log_ls2: torch.Tensor,
        log_sf2: torch.Tensor,
    ) -> torch.Tensor:
        k32 = _matern32_kernel(a, b, log_ls1, log_sf1)
        ls2 = torch.exp(log_ls2.clamp(-4.5, 4.0))
        sf2_sq = torch.exp(2.0 * log_sf2.clamp(-3.0, 3.0))
        d2 = torch.cdist(a / ls2, b / ls2, p=2.0).clamp(min=1e-6)
        return k32 + sf2_sq * torch.exp(-d2)

    def fit(
        self,
        df_tr: pd.DataFrame,
        y_tr: np.ndarray,
        *,
        steps: int = 300,
        lr: float = 0.05,
        device: torch.device | str = "cpu",
        seed: int = 42,
    ) -> "MultiScaleARDGP":
        raw = self._extract_raw(df_tr, fit=True)
        self.scaler_ = StandardScaler().fit(raw)
        x_np = self.scaler_.transform(raw).astype(np.float32)
        y_np = y_tr.astype(np.float32)
        if len(x_np) > self.max_points:
            rng = np.random.RandomState(seed)
            sub = rng.choice(len(x_np), size=self.max_points, replace=False)
            x_np, y_np = x_np[sub], y_np[sub]

        xt = torch.from_numpy(x_np).float().to(device)
        yt = torch.from_numpy(y_np).float().to(device)
        n_pts, dim = xt.shape
        log_ls1 = nn.Parameter(torch.zeros(dim, device=device))
        log_sf1 = nn.Parameter(torch.tensor(0.0, device=device))
        log_ls2 = nn.Parameter(torch.full((dim,), -1.5, device=device))
        log_sf2 = nn.Parameter(torch.tensor(-0.5, device=device))
        log_sn = nn.Parameter(torch.tensor(-1.5, device=device))
        opt = torch.optim.Adam([log_ls1, log_sf1, log_ls2, log_sf2, log_sn], lr=lr)
        eye = torch.eye(n_pts, device=device)

        for _ in range(steps):
            noise = torch.exp(2.0 * log_sn.clamp(-4.0, 2.0)) + 1e-4
            k_mat = self._kernel(xt, xt, log_ls1, log_sf1, log_ls2, log_sf2) + noise * eye
            chol = torch.linalg.cholesky(k_mat)
            alpha = torch.cholesky_solve(yt.unsqueeze(-1), chol)
            nll = 0.5 * (yt @ alpha.squeeze(-1)) + chol.diagonal().log().sum()
            opt.zero_grad()
            nll.backward()
            opt.step()

        with torch.no_grad():
            noise = torch.exp(2.0 * log_sn.clamp(-4.0, 2.0)) + 1e-4
            k_mat = self._kernel(xt, xt, log_ls1, log_sf1, log_ls2, log_sf2) + noise * eye
            chol = torch.linalg.cholesky(k_mat)
            alpha = torch.cholesky_solve(yt.unsqueeze(-1), chol).squeeze(-1)

        self.x_train_ = x_np
        self.L_ = chol.cpu().numpy().astype(np.float32)
        self.alpha_ = alpha.cpu().numpy().astype(np.float32)
        self.log_ls1_ = log_ls1.detach().cpu().numpy().astype(np.float32)
        self.log_sf1_ = float(log_sf1.detach().cpu().item())
        self.log_ls2_ = log_ls2.detach().cpu().numpy().astype(np.float32)
        self.log_sf2_ = float(log_sf2.detach().cpu().item())
        self.log_sn_ = float(log_sn.detach().cpu().item())
        return self

    @torch.no_grad()
    def fit_with_loo(
        self,
        df_tr: pd.DataFrame,
        y_tr: np.ndarray,
        *,
        steps: int = 250,
        lr: float = 0.05,
        device: torch.device | str = "cpu",
        seed: int = 42,
    ) -> tuple["MultiScaleARDGP", dict[str, np.ndarray]]:
        """Fit on 100% of ``df_tr`` and return exact closed-form Leave-One-Out predictions."""
        with torch.enable_grad():
            self.fit(df_tr, y_tr, steps=steps, lr=lr, device=device, seed=seed)
        assert self.L_ is not None and self.alpha_ is not None
        if len(df_tr) <= self.max_points:
            chol = torch.from_numpy(self.L_).float().to(device)
            k_inv_diag = torch.cholesky_inverse(chol).diagonal().clamp(min=1e-6).cpu().numpy()
            y_np = y_tr.astype(np.float32)
            mu_loo = (y_np - self.alpha_ / k_inv_diag).astype(np.float32)
            std_loo = np.sqrt(1.0 / k_inv_diag).astype(np.float32)
            z_qs = np.array([sp_norm.ppf(q) for q in QUANTILES_9], dtype=np.float32)
            qs_loo = (mu_loo[:, None] + std_loo[:, None] * z_qs[None, :]).astype(np.float32)
            return self, {"y_mean": mu_loo, "quantiles": qs_loo}
        return self, self.predict(df_tr, device=device)

    @torch.no_grad()
    def predict(self, df: pd.DataFrame, device: torch.device | str = "cpu") -> dict[str, np.ndarray]:
        assert (
            self.scaler_ is not None
            and self.x_train_ is not None
            and self.L_ is not None
            and self.alpha_ is not None
            and self.log_ls1_ is not None
            and self.log_ls2_ is not None
        )
        raw = self._extract_raw(df, fit=False)
        x_np = self.scaler_.transform(raw).astype(np.float32)
        xe = torch.from_numpy(x_np).float().to(device)
        xt = torch.from_numpy(self.x_train_).float().to(device)
        chol = torch.from_numpy(self.L_).float().to(device)
        alpha = torch.from_numpy(self.alpha_).float().to(device)
        log_ls1 = torch.from_numpy(self.log_ls1_).float().to(device)
        log_sf1 = torch.tensor(self.log_sf1_, dtype=torch.float32, device=device)
        log_ls2 = torch.from_numpy(self.log_ls2_).float().to(device)
        log_sf2 = torch.tensor(self.log_sf2_, dtype=torch.float32, device=device)
        log_sn = torch.tensor(self.log_sn_, dtype=torch.float32, device=device)

        ks = self._kernel(xe, xt, log_ls1, log_sf1, log_ls2, log_sf2)
        mu = (ks @ alpha).cpu().numpy().astype(np.float32)
        v = torch.linalg.solve_triangular(chol, ks.T, upper=False)
        noise = torch.exp(2.0 * log_sn.clamp(-4.0, 2.0)) + 1e-4
        k_diag = torch.exp(2.0 * log_sf1.clamp(-3.0, 3.0)) + torch.exp(2.0 * log_sf2.clamp(-3.0, 3.0)) + noise
        var = (k_diag - (v**2).sum(dim=0)).clamp(min=1e-6)
        std = torch.sqrt(var).cpu().numpy().astype(np.float32)

        z_qs = np.array([sp_norm.ppf(q) for q in QUANTILES_9], dtype=np.float32)
        qs = (mu[:, None] + std[:, None] * z_qs[None, :]).astype(np.float32)
        return {"y_mean": mu, "quantiles": qs}

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_cols": self.num_cols,
            "max_points": self.max_points,
            "medians": self.medians_,
            "scaler": self.scaler_,
            "x_train": self.x_train_,
            "L": self.L_,
            "alpha": self.alpha_,
            "log_ls1": self.log_ls1_,
            "log_sf1": self.log_sf1_,
            "log_ls2": self.log_ls2_,
            "log_sf2": self.log_sf2_,
            "log_sn": self.log_sn_,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MultiScaleARDGP":
        obj = cls(d["num_cols"], max_points=d["max_points"])
        obj.medians_ = list(d["medians"])
        obj.scaler_ = d["scaler"]
        obj.x_train_ = d["x_train"]
        obj.L_ = d["L"]
        obj.alpha_ = d["alpha"]
        obj.log_ls1_ = d["log_ls1"]
        obj.log_sf1_ = float(d["log_sf1"])
        obj.log_ls2_ = d["log_ls2"]
        obj.log_sf2_ = float(d["log_sf2"])
        obj.log_sn_ = float(d["log_sn"])
        return obj


class MixedMultiScaleARDGP:
    """Multi-Scale ARD-GP for mixed numeric + categorical regression via 5-fold OOF target encoding."""

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str],
        max_points: int = 2500,
        m_smooth: float = 10.0,
    ):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.max_points = int(max_points)
        self.m_smooth = float(m_smooth)
        self.global_mean_: float = 0.0
        self.cat_encs_: dict[str, dict[str, float]] = {}
        self.te_cols_: list[str] = []
        self.gp_: MultiScaleARDGP | None = None

    def fit(
        self,
        df_tr: pd.DataFrame,
        y_tr: np.ndarray,
        *,
        steps: int = 350,
        lr: float = 0.05,
        device: torch.device | str = "cpu",
        seed: int = 42,
    ) -> "MixedMultiScaleARDGP":
        y_f = y_tr.astype(np.float32)
        g_mean = float(np.mean(y_f))
        self.global_mean_ = g_mean
        self.cat_encs_ = {}
        tr_te = df_tr[self.num_cols].copy() if self.num_cols else pd.DataFrame(index=df_tr.index)
        te_cols = list(self.num_cols)

        kf = KFold(n_splits=min(5, max(2, len(df_tr) // 10)), shuffle=True, random_state=seed)
        for c in self.cat_cols:
            s_tr = df_tr[c].astype("object").fillna("__NA__").astype(str)
            oof_c = np.full(len(df_tr), g_mean, dtype=np.float32)
            for ti, vi in kf.split(df_tr):
                grp = pd.DataFrame({"k": s_tr.iloc[ti].values, "y": y_f[ti]}).groupby("k")["y"].agg(["count", "mean"])
                enc = ((grp["count"] * grp["mean"] + self.m_smooth * g_mean) / (grp["count"] + self.m_smooth)).to_dict()
                oof_c[vi] = [enc.get(v, g_mean) for v in s_tr.iloc[vi].values]
            grp_all = pd.DataFrame({"k": s_tr.values, "y": y_f}).groupby("k")["y"].agg(["count", "mean"])
            enc_all = ((grp_all["count"] * grp_all["mean"] + self.m_smooth * g_mean) / (grp_all["count"] + self.m_smooth)).to_dict()
            self.cat_encs_[c] = {str(k): float(v) for k, v in enc_all.items()}
            col_name = f"__te_{c}"
            tr_te[col_name] = oof_c
            te_cols.append(col_name)

        self.te_cols_ = te_cols
        self.gp_ = MultiScaleARDGP(te_cols, max_points=self.max_points).fit(
            tr_te, y_f, steps=steps, lr=lr, device=device, seed=seed
        )
        return self

    def fit_with_loo(
        self,
        df_tr: pd.DataFrame,
        y_tr: np.ndarray,
        *,
        steps: int = 250,
        lr: float = 0.05,
        device: torch.device | str = "cpu",
        seed: int = 42,
    ) -> tuple["MixedMultiScaleARDGP", dict[str, np.ndarray]]:
        """Fit on 100% of ``df_tr`` with OOF target encoding and return exact analytic LOO predictions."""
        y_f = y_tr.astype(np.float32)
        g_mean = float(np.mean(y_f))
        self.global_mean_ = g_mean
        self.cat_encs_ = {}
        tr_te = df_tr[self.num_cols].copy() if self.num_cols else pd.DataFrame(index=df_tr.index)
        te_cols = list(self.num_cols)

        kf = KFold(n_splits=min(5, max(2, len(df_tr) // 10)), shuffle=True, random_state=seed)
        for c in self.cat_cols:
            s_tr = df_tr[c].astype("object").fillna("__NA__").astype(str)
            oof_c = np.full(len(df_tr), g_mean, dtype=np.float32)
            for ti, vi in kf.split(df_tr):
                grp = pd.DataFrame({"k": s_tr.iloc[ti].values, "y": y_f[ti]}).groupby("k")["y"].agg(["count", "mean"])
                enc = ((grp["count"] * grp["mean"] + self.m_smooth * g_mean) / (grp["count"] + self.m_smooth)).to_dict()
                oof_c[vi] = [enc.get(v, g_mean) for v in s_tr.iloc[vi].values]
            grp_all = pd.DataFrame({"k": s_tr.values, "y": y_f}).groupby("k")["y"].agg(["count", "mean"])
            enc_all = ((grp_all["count"] * grp_all["mean"] + self.m_smooth * g_mean) / (grp_all["count"] + self.m_smooth)).to_dict()
            self.cat_encs_[c] = {str(k): float(v) for k, v in enc_all.items()}
            col_name = f"__te_{c}"
            tr_te[col_name] = oof_c
            te_cols.append(col_name)

        self.te_cols_ = te_cols
        self.gp_, loo_pred = MultiScaleARDGP(te_cols, max_points=self.max_points).fit_with_loo(
            tr_te, y_f, steps=steps, lr=lr, device=device, seed=seed
        )
        return self, loo_pred

    def predict(self, df: pd.DataFrame, device: torch.device | str = "cpu") -> dict[str, np.ndarray]:
        assert self.gp_ is not None
        df_te = df[self.num_cols].copy() if self.num_cols else pd.DataFrame(index=df.index)
        for c in self.cat_cols:
            s = df[c].astype("object").fillna("__NA__").astype(str)
            enc = self.cat_encs_.get(c, {})
            df_te[f"__te_{c}"] = np.array([enc.get(v, self.global_mean_) for v in s.values], dtype=np.float32)
        return self.gp_.predict(df_te, device=device)

    def to_dict(self) -> dict[str, Any]:
        assert self.gp_ is not None
        return {
            "num_cols": self.num_cols,
            "cat_cols": self.cat_cols,
            "max_points": self.max_points,
            "m_smooth": self.m_smooth,
            "global_mean": self.global_mean_,
            "cat_encs": self.cat_encs_,
            "te_cols": self.te_cols_,
            "gp": self.gp_.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MixedMultiScaleARDGP":
        obj = cls(d["num_cols"], d["cat_cols"], max_points=d["max_points"], m_smooth=d.get("m_smooth", 10.0))
        obj.global_mean_ = float(d["global_mean"])
        obj.cat_encs_ = d["cat_encs"]
        obj.te_cols_ = list(d["te_cols"])
        obj.gp_ = MultiScaleARDGP.from_dict(d["gp"])
        return obj


class RidgePLEHead:
    """Convex L2-regularized Ridge regression head on ``[PLE(x_num), RZ(x_num), OneHot(x_cat)]``."""

    def __init__(self, num_cols: list[str], cat_cols: list[str], n_bins: int = 24):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.n_bins = int(n_bins)
        self.prep_: PLETabularPreprocessor | None = None
        self.ohe_: OneHotEncoder | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.alpha_: float = 1.0

    def _featurize(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if fit:
            self.prep_ = PLETabularPreprocessor(self.num_cols, self.cat_cols, n_bins=self.n_bins).fit(df)
        assert self.prep_ is not None
        t = self.prep_.transform(df)
        parts: list[np.ndarray] = []
        if t["x_ple"].shape[1] > 0:
            parts.append(t["x_ple"])
        if t["x_rz"].shape[1] > 0:
            parts.append(t["x_rz"])
        if self.cat_cols:
            cat_df = df[self.cat_cols].astype("object").fillna("__NA__").astype(str)
            if fit:
                self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                c_mat = self.ohe_.fit_transform(cat_df)
            else:
                assert self.ohe_ is not None
                c_mat = self.ohe_.transform(cat_df)
            parts.append(c_mat.astype(np.float32))
        if not parts:
            return np.zeros((len(df), 1), dtype=np.float32)
        return np.concatenate(parts, axis=1).astype(np.float32)

    def fit(self, df_tr: pd.DataFrame, y_tr: np.ndarray) -> "RidgePLEHead":
        x_mat = self._featurize(df_tr, fit=True)
        ridge = RidgeCV(alphas=np.logspace(0, 5, 25)).fit(x_mat, y_tr.astype(np.float32))
        self.coef_ = ridge.coef_.astype(np.float32)
        self.intercept_ = float(ridge.intercept_)
        self.alpha_ = float(ridge.alpha_)
        resid = y_tr.astype(np.float32) - (x_mat @ self.coef_ + self.intercept_)
        self.resid_std_ = max(float(np.std(resid)), 1e-4)
        return self

    def predict(
        self,
        df: pd.DataFrame,
        ref_pred: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        assert self.coef_ is not None
        x_mat = self._featurize(df, fit=False)
        ym = (x_mat @ self.coef_ + self.intercept_).astype(np.float32)
        if ref_pred is not None and "quantiles" in ref_pred:
            qs = (ref_pred["quantiles"] + (ym - ref_pred["y_mean"])[:, None]).astype(np.float32)
        else:
            std = float(getattr(self, "resid_std_", 0.25))
            z_qs = np.array([sp_norm.ppf(q) for q in QUANTILES_9], dtype=np.float32)
            qs = (ym[:, None] + std * z_qs[None, :]).astype(np.float32)
        return {"y_mean": ym, "quantiles": qs}

    def to_dict(self) -> dict[str, Any]:
        assert self.prep_ is not None
        return {
            "num_cols": self.num_cols,
            "cat_cols": self.cat_cols,
            "n_bins": self.n_bins,
            "prep": self.prep_.to_state_dict(),
            "ohe": self.ohe_,
            "coef": self.coef_,
            "intercept": self.intercept_,
            "alpha": self.alpha_,
            "resid_std": float(getattr(self, "resid_std_", 0.25)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RidgePLEHead":
        obj = cls(d["num_cols"], d["cat_cols"], n_bins=d["n_bins"])
        obj.prep_ = PLETabularPreprocessor.from_state_dict(d["prep"])
        obj.ohe_ = d["ohe"]
        obj.coef_ = d["coef"]
        obj.intercept_ = float(d["intercept"])
        obj.alpha_ = float(d.get("alpha", 1.0))
        obj.resid_std_ = float(d.get("resid_std", 0.25))
        return obj


class KernelPLEHead:
    """RBF/Laplacian Kernel Ridge head tuned strictly via 5-fold CV on ``[PLE, RZ, OneHot]``."""

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str],
        n_bins: int = 24,
        max_points: int = 2500,
    ):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.n_bins = int(n_bins)
        self.max_points = int(max_points)
        self.prep_: PLETabularPreprocessor | None = None
        self.ohe_: OneHotEncoder | None = None
        self.scaler_: StandardScaler | None = None
        self.krr_: KernelRidge | None = None
        self.best_cfg_: tuple[str, float, float] | None = None

    def _featurize(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        if fit:
            self.prep_ = PLETabularPreprocessor(self.num_cols, self.cat_cols, n_bins=self.n_bins).fit(df)
        assert self.prep_ is not None
        t = self.prep_.transform(df)
        parts: list[np.ndarray] = []
        if t["x_ple"].shape[1] > 0:
            parts.append(t["x_ple"])
        if t["x_rz"].shape[1] > 0:
            parts.append(t["x_rz"])
        if self.cat_cols:
            cat_df = df[self.cat_cols].astype("object").fillna("__NA__").astype(str)
            if fit:
                self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                c_mat = self.ohe_.fit_transform(cat_df)
            else:
                assert self.ohe_ is not None
                c_mat = self.ohe_.transform(cat_df)
            parts.append(c_mat.astype(np.float32))
        x_mat = (
            np.concatenate(parts, axis=1).astype(np.float64)
            if parts
            else np.zeros((len(df), 1), dtype=np.float64)
        )
        if fit:
            self.scaler_ = StandardScaler().fit(x_mat)
        assert self.scaler_ is not None
        return self.scaler_.transform(x_mat)

    def fit(
        self,
        df_tr: pd.DataFrame,
        y_tr: np.ndarray,
        *,
        normalizer: Any | None = None,
        seed: int = 42,
    ) -> "KernelPLEHead":
        if len(df_tr) > self.max_points:
            rng = np.random.RandomState(seed)
            sub = rng.choice(len(df_tr), size=self.max_points, replace=False)
            df_fit = df_tr.iloc[sub].reset_index(drop=True)
            y_fit = y_tr[sub].astype(np.float64)
        else:
            df_fit = df_tr
            y_fit = y_tr.astype(np.float64)

        x_mat = self._featurize(df_fit, fit=True)
        y_ref = normalizer.inverse_transform(y_fit) if normalizer is not None else y_fit
        kf = KFold(n_splits=min(5, max(2, len(df_fit) // 10)), shuffle=True, random_state=seed)

        best_cv = float("inf")
        best_cfg = ("rbf", 0.2, 1e-3)
        for kern in ("rbf", "laplacian"):
            for alpha in (1e-2, 5e-2, 0.2, 1.0):
                for gamma in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
                    oof = np.zeros_like(y_fit)
                    for ti, vi in kf.split(x_mat):
                        m = KernelRidge(alpha=alpha, kernel=kern, gamma=gamma).fit(x_mat[ti], y_fit[ti])
                        oof[vi] = m.predict(x_mat[vi])
                    oof_cmp = normalizer.inverse_transform(oof) if normalizer is not None else oof
                    cv_rmse = float(np.sqrt(np.mean((oof_cmp - y_ref) ** 2)))
                    if cv_rmse < best_cv:
                        best_cv = cv_rmse
                        best_cfg = (kern, alpha, gamma)

        self.best_cfg_ = best_cfg
        self.krr_ = KernelRidge(alpha=best_cfg[1], kernel=best_cfg[0], gamma=best_cfg[2]).fit(x_mat, y_fit)
        return self

    def fit_with_loo(
        self,
        df_tr: pd.DataFrame,
        y_tr: np.ndarray,
        *,
        normalizer: Any | None = None,
        device: torch.device | str = "cpu",
        seed: int = 42,
    ) -> tuple["KernelPLEHead", dict[str, np.ndarray]]:
        """Fit on 100% of ``df_tr`` using fast GPU eigendecomposition exact LOO over (kernel, gamma, alpha)."""
        if len(df_tr) > self.max_points:
            rng = np.random.RandomState(seed)
            sub = rng.choice(len(df_tr), size=self.max_points, replace=False)
            df_fit = df_tr.iloc[sub].reset_index(drop=True)
            y_fit = y_tr[sub].astype(np.float64)
            is_sub = True
        else:
            df_fit = df_tr
            y_fit = y_tr.astype(np.float64)
            is_sub = False

        x_mat = self._featurize(df_fit, fit=True)
        y_ref = normalizer.inverse_transform(y_fit) if normalizer is not None else y_fit
        xt = torch.from_numpy(x_mat).float().to(device)
        yt = torch.from_numpy(y_fit).float().to(device)
        sq_dist = torch.cdist(xt, xt, p=2.0).pow(2)
        l1_dist = torch.cdist(xt, xt, p=1.0)

        best_rmse = float("inf")
        best_cfg = ("rbf", 0.2, 1e-3)
        best_loo = np.zeros_like(y_fit, dtype=np.float32)

        eye_n = torch.eye(len(xt), dtype=torch.float64, device=device)
        yt_d = yt.double()
        with torch.no_grad():
            for kern, dist in (("rbf", sq_dist), ("laplacian", l1_dist)):
                for gamma in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
                    K = torch.exp(-gamma * dist.double()) + 1e-6 * eye_n
                    try:
                        evals, evecs = torch.linalg.eigh(K)
                    except RuntimeError:
                        continue
                    evals = evals.clamp(min=0.0)
                    qty = evecs.T @ yt_d
                    evecs_sq = evecs.pow(2)
                    for alpha in (1e-2, 5e-2, 0.2, 1.0):
                        shrink = evals / (evals + alpha)
                        y_hat = evecs @ (shrink * qty)
                        h_diag = (evecs_sq @ shrink).clamp(max=1.0 - 1e-5)
                        loo = (yt_d - (yt_d - y_hat) / (1.0 - h_diag)).cpu().numpy()
                        loo_cmp = normalizer.inverse_transform(loo) if normalizer is not None else loo
                        rmse = float(np.sqrt(np.mean((loo_cmp - y_ref) ** 2)))
                        if rmse < best_rmse:
                            best_rmse = rmse
                            best_cfg = (kern, alpha, gamma)
                            best_loo = loo.astype(np.float32)

        self.best_cfg_ = best_cfg
        self.krr_ = KernelRidge(alpha=best_cfg[1], kernel=best_cfg[0], gamma=best_cfg[2]).fit(x_mat, y_fit)
        self.resid_std_ = max(float(np.std(y_fit - best_loo)), 1e-4)
        z_qs = np.array([sp_norm.ppf(q) for q in QUANTILES_9], dtype=np.float32)
        if not is_sub:
            qs_loo = (best_loo[:, None] + self.resid_std_ * z_qs[None, :]).astype(np.float32)
            return self, {"y_mean": best_loo, "quantiles": qs_loo}
        return self, self.predict(df_tr)

    def predict(
        self,
        df: pd.DataFrame,
        ref_pred: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        assert self.krr_ is not None
        x_mat = self._featurize(df, fit=False)
        ym = self.krr_.predict(x_mat).astype(np.float32)
        if ref_pred is not None and "quantiles" in ref_pred:
            qs = (ref_pred["quantiles"] + (ym - ref_pred["y_mean"])[:, None]).astype(np.float32)
        else:
            std = float(getattr(self, "resid_std_", 0.25))
            z_qs = np.array([sp_norm.ppf(q) for q in QUANTILES_9], dtype=np.float32)
            qs = (ym[:, None] + std * z_qs[None, :]).astype(np.float32)
        return {"y_mean": ym, "quantiles": qs}

    def to_dict(self) -> dict[str, Any]:
        assert self.prep_ is not None
        return {
            "num_cols": self.num_cols,
            "cat_cols": self.cat_cols,
            "n_bins": self.n_bins,
            "max_points": self.max_points,
            "prep": self.prep_.to_state_dict(),
            "ohe": self.ohe_,
            "scaler": self.scaler_,
            "krr": self.krr_,
            "best_cfg": self.best_cfg_,
            "resid_std": float(getattr(self, "resid_std_", 0.25)),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "KernelPLEHead":
        obj = cls(d["num_cols"], d["cat_cols"], n_bins=d["n_bins"], max_points=d.get("max_points", 2500))
        obj.prep_ = PLETabularPreprocessor.from_state_dict(d["prep"])
        obj.ohe_ = d["ohe"]
        obj.scaler_ = d["scaler"]
        obj.krr_ = d["krr"]
        obj.best_cfg_ = tuple(d["best_cfg"]) if d.get("best_cfg") is not None else None
        obj.resid_std_ = float(d.get("resid_std", 0.25))
        return obj


class RidgePLEClassifier:
    """L2-regularized multinomial logistic head over PLE + one-hot categorical features."""

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str],
        n_bins: int = 24,
    ) -> None:
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.n_bins = int(n_bins)
        self.prep_: PLETabularPreprocessor | None = None
        self.ohe_: Any = None
        self.scaler_: Any = None
        self.clf_: Any = None
        self.n_classes_: int = 2

    def _featurize(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        if fit:
            self.prep_ = PLETabularPreprocessor(self.num_cols, self.cat_cols, n_bins=self.n_bins).fit(df)
        assert self.prep_ is not None
        f = self.prep_.transform(df)
        parts: list[np.ndarray] = []
        if f["x_ple"].shape[1] > 0:
            parts.append(f["x_ple"].astype(np.float64))
        if f["x_rz"].shape[1] > 0:
            parts.append(f["x_rz"].astype(np.float64))
        if self.cat_cols:
            cat_df = df[self.cat_cols].astype(str).fillna("__MISSING__")
            if fit:
                self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                parts.append(self.ohe_.fit_transform(cat_df))
            else:
                parts.append(self.ohe_.transform(cat_df))
        X = np.hstack(parts) if parts else np.zeros((len(df), 1), dtype=np.float64)
        if fit:
            self.scaler_ = StandardScaler().fit(X)
        return self.scaler_.transform(X)

    def fit(self, df_tr: pd.DataFrame, y_tr: np.ndarray, *, seed: int = 42) -> RidgePLEClassifier:
        from sklearn.linear_model import LogisticRegressionCV

        X = self._featurize(df_tr, fit=True)
        y = np.asarray(y_tr, dtype=np.int64)
        self.n_classes_ = int(len(np.unique(y)))
        min_cls = int(np.bincount(y).min())
        cv = max(2, min(5, min_cls))
        self.clf_ = LogisticRegressionCV(
            Cs=np.logspace(-3, 2, 10),
            cv=cv,
            l1_ratios=(0.0,),
            scoring="neg_log_loss",
            use_legacy_attributes=False,
            max_iter=500,
            random_state=seed,
        ).fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        X = self._featurize(df, fit=False)
        probs = np.clip(self.clf_.predict_proba(X), 1e-12, 1.0).astype(np.float32)
        logits = np.log(probs).astype(np.float32)
        return {"probs": probs, "logits": logits}


class KernelPLEClassifier:
    """Multi-scale RBF + Laplacian Nyström logistic classifier over PLE + categorical features."""

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str],
        n_bins: int = 24,
        max_points: int = 2500,
    ) -> None:
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.n_bins = int(n_bins)
        self.max_points = int(max_points)
        self.prep_: PLETabularPreprocessor | None = None
        self.ohe_: Any = None
        self.scaler_: Any = None
        self.clf_: Any = None

    def _featurize_raw(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        if fit:
            self.prep_ = PLETabularPreprocessor(self.num_cols, self.cat_cols, n_bins=self.n_bins).fit(df)
        assert self.prep_ is not None
        f = self.prep_.transform(df)
        parts: list[np.ndarray] = []
        if f["x_ple"].shape[1] > 0:
            parts.append(f["x_ple"].astype(np.float64))
        if self.cat_cols:
            cat_df = df[self.cat_cols].astype(str).fillna("__MISSING__")
            if fit:
                self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                parts.append(self.ohe_.fit_transform(cat_df))
            else:
                parts.append(self.ohe_.transform(cat_df))
        X = np.hstack(parts) if parts else np.zeros((len(df), 1), dtype=np.float64)
        if fit:
            self.scaler_ = StandardScaler().fit(X)
        return self.scaler_.transform(X)

    def fit(self, df_tr: pd.DataFrame, y_tr: np.ndarray, *, seed: int = 42) -> KernelPLEClassifier:
        from sklearn.kernel_approximation import Nystroem
        from sklearn.linear_model import LogisticRegressionCV

        X = self._featurize_raw(df_tr, fit=True)
        y = np.asarray(y_tr, dtype=np.int64)
        self.cat_enc_ = CategoricalTEOHEEncoder(
            self.cat_cols, task="classification", n_classes=int(len(np.unique(y)))
        )
        te = self.cat_enc_.fit_transform(df_tr, y, seed=seed)
        if te.shape[1] > 0:
            X = np.hstack([X, te]).astype(np.float64)

        d = max(1, X.shape[1])
        n_each = min(len(df_tr), 128)
        min_cls = int(np.bincount(y).min())
        cv = max(2, min(3, min_cls))

        # Single concatenated multi-scale RBF + Laplacian Nyström map (6x faster & multi-scale)
        self.nystroem_list_ = [
            Nystroem(kernel="rbf", gamma=0.5 / d, n_components=n_each, random_state=seed),
            Nystroem(kernel="rbf", gamma=2.0 / d, n_components=n_each, random_state=seed + 1),
            Nystroem(kernel="laplacian", gamma=1.0 / d, n_components=n_each, random_state=seed + 2),
        ]
        K = np.hstack([nys.fit_transform(X) for nys in self.nystroem_list_])
        self.k_scaler_ = StandardScaler().fit(K)
        Ks = self.k_scaler_.transform(K)
        self.clf_ = LogisticRegressionCV(
            Cs=np.logspace(-2, 1, 6),
            cv=cv,
            l1_ratios=(0.0,),
            scoring="neg_log_loss",
            use_legacy_attributes=False,
            max_iter=300,
            random_state=seed,
        ).fit(Ks, y)
        return self

    def predict(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        X = self._featurize_raw(df, fit=False)
        if getattr(self, "cat_enc_", None) is not None and self.cat_enc_.out_dim_ > 0:
            te = self.cat_enc_.transform(df)
            X = np.hstack([X, te]).astype(np.float64)
        K = np.hstack([nys.transform(X) for nys in self.nystroem_list_])
        Ks = self.k_scaler_.transform(K)
        probs = np.clip(self.clf_.predict_proba(Ks), 1e-12, 1.0).astype(np.float32)
        logits = np.log(probs).astype(np.float32)
        return {"probs": probs, "logits": logits}


class MultiScaleARDGPClassifier:
    """Exact-LOO Multi-Scale Matérn-3/2 + Matérn-1/2 + Linear ARD Kernel Classifier.

    Learns per-feature Automatic Relevance Determination (ARD) lengthscales directly
    by minimizing exact closed-form Leave-One-Out (LOO) cross-entropy via Cholesky
    factorization on GPU/CPU. Uses 100% of training data with zero decision trees.
    """

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str],
        max_points: int = 1000,
        m_smooth: float = 10.0,
    ) -> None:
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.max_points = int(max_points)
        self.m_smooth = float(m_smooth)
        self.n_classes_: int = 2
        self.class_priors_: np.ndarray | None = None
        self.cat_encs_: dict[str, dict[str, np.ndarray]] = {}
        self.ohe_: OneHotEncoder | None = None
        self.low_cat_cols_: list[str] = []
        self.medians_: list[float] = []
        self.scaler_: StandardScaler | None = None
        self.x_train_: np.ndarray | None = None
        self.alpha_: np.ndarray | None = None
        self.log_ls1_: np.ndarray | None = None
        self.log_sf1_: float = 0.0
        self.log_ls2_: np.ndarray | None = None
        self.log_sf2_: float = -0.5
        self.log_lin_: float = -1.0
        self.log_sn_: float = -1.0
        self.log_scale_: float = 1.0

    def _featurize(
        self,
        df: pd.DataFrame,
        y: np.ndarray | None = None,
        *,
        fit: bool = False,
        seed: int = 42,
    ) -> np.ndarray:
        from sklearn.model_selection import StratifiedKFold

        parts: list[np.ndarray] = []
        if self.num_cols:
            if fit:
                self.medians_ = []
            num_arr = np.zeros((len(df), len(self.num_cols)), dtype=np.float32)
            for j, c in enumerate(self.num_cols):
                v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
                if fit:
                    med = float(np.nanmedian(v)) if np.any(np.isfinite(v)) else 0.0
                    self.medians_.append(med)
                else:
                    med = self.medians_[j]
                num_arr[:, j] = np.where(np.isfinite(v), v, med).astype(np.float32)
            parts.append(num_arr)

        if self.cat_cols:
            if fit:
                assert y is not None
                y_int = np.asarray(y, dtype=np.int64)
                self.n_classes_ = int(len(np.unique(y_int)))
                priors = np.bincount(y_int, minlength=self.n_classes_).astype(np.float64)
                priors = priors / max(1.0, float(priors.sum()))
                self.class_priors_ = priors.astype(np.float32)
                self.cat_encs_ = {}
                self.low_cat_cols_ = [c for c in self.cat_cols if df[c].nunique(dropna=False) <= 12]

                min_cls = int(np.bincount(y_int).min())
                skf = StratifiedKFold(n_splits=max(2, min(5, min_cls)), shuffle=True, random_state=seed)
                te_dim = self.n_classes_ if self.n_classes_ > 2 else 1
                te_list: list[np.ndarray] = []

                for c in self.cat_cols:
                    s = df[c].astype("object").fillna("__NA__").astype(str).to_numpy()
                    oof_te = np.zeros((len(df), te_dim), dtype=np.float32)
                    prior_vec = priors[1:2] if self.n_classes_ == 2 else priors
                    for ti, vi in skf.split(df, y_int):
                        y_ti = y_int[ti]
                        s_ti = s[ti]
                        enc_map: dict[str, np.ndarray] = {}
                        for val in np.unique(s_ti):
                            mask = s_ti == val
                            cnt = float(mask.sum())
                            if self.n_classes_ == 2:
                                rate = (float((y_ti[mask] == 1).sum()) + self.m_smooth * prior_vec[0]) / (
                                    cnt + self.m_smooth
                                )
                                enc_map[val] = np.array([rate], dtype=np.float32)
                            else:
                                cnts = np.bincount(y_ti[mask], minlength=self.n_classes_).astype(np.float64)
                                enc_map[val] = ((cnts + self.m_smooth * priors) / (cnt + self.m_smooth)).astype(
                                    np.float32
                                )
                        for idx_v in vi:
                            oof_te[idx_v] = enc_map.get(s[idx_v], prior_vec.astype(np.float32))
                    te_list.append(oof_te)

                    full_map: dict[str, np.ndarray] = {}
                    for val in np.unique(s):
                        mask = s == val
                        cnt = float(mask.sum())
                        if self.n_classes_ == 2:
                            rate = (float((y_int[mask] == 1).sum()) + self.m_smooth * prior_vec[0]) / (
                                cnt + self.m_smooth
                            )
                            full_map[str(val)] = np.array([rate], dtype=np.float32)
                        else:
                            cnts = np.bincount(y_int[mask], minlength=self.n_classes_).astype(np.float64)
                            full_map[str(val)] = ((cnts + self.m_smooth * priors) / (cnt + self.m_smooth)).astype(
                                np.float32
                            )
                    self.cat_encs_[c] = full_map
                parts.append(np.hstack(te_list))
            else:
                assert self.class_priors_ is not None
                prior_vec = (
                    self.class_priors_[1:2] if self.n_classes_ == 2 else self.class_priors_
                ).astype(np.float32)
                te_list = []
                for c in self.cat_cols:
                    s = df[c].astype("object").fillna("__NA__").astype(str).to_numpy()
                    enc_map = self.cat_encs_.get(c, {})
                    arr = np.stack([enc_map.get(v, prior_vec) for v in s], axis=0)
                    te_list.append(arr)
                parts.append(np.hstack(te_list))

            if self.low_cat_cols_:
                cat_df = df[self.low_cat_cols_].astype("object").fillna("__NA__").astype(str)
                if fit:
                    self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                    parts.append(self.ohe_.fit_transform(cat_df).astype(np.float32))
                elif self.ohe_ is not None:
                    parts.append(self.ohe_.transform(cat_df).astype(np.float32))

        x_mat = np.hstack(parts).astype(np.float32) if parts else np.zeros((len(df), 1), dtype=np.float32)
        if fit:
            self.scaler_ = StandardScaler().fit(x_mat)
        assert self.scaler_ is not None
        return np.clip(self.scaler_.transform(x_mat), -6.0, 6.0).astype(np.float32)

    @staticmethod
    def _kernel(
        a: torch.Tensor,
        b: torch.Tensor,
        log_ls1: torch.Tensor,
        log_sf1: torch.Tensor,
        log_ls2: torch.Tensor,
        log_sf2: torch.Tensor,
        log_lin: torch.Tensor,
    ) -> torch.Tensor:
        k32 = _matern32_kernel(a, b, log_ls1, log_sf1)
        ls2 = torch.exp(log_ls2.clamp(-4.0, 4.0))
        sf2_sq = torch.exp(2.0 * log_sf2.clamp(-3.0, 3.0))
        d2 = torch.cdist(a / ls2, b / ls2, p=2.0).clamp(min=1e-6)
        lin_w = torch.exp(2.0 * log_lin.clamp(-4.0, 2.0)) / max(1, a.shape[1])
        k_lin = lin_w * (a @ b.T)
        return k32 + sf2_sq * torch.exp(-d2) + k_lin

    def fit_with_loo(
        self,
        df_tr: pd.DataFrame,
        y_tr: np.ndarray,
        *,
        steps: int = 120,
        lr: float = 0.06,
        device: torch.device | str = "cpu",
        seed: int = 42,
    ) -> tuple["MultiScaleARDGPClassifier", dict[str, np.ndarray]]:
        """Fit on 100% of ``df_tr`` by minimizing exact analytic LOO cross-entropy."""
        import torch.nn.functional as F

        y_int = np.asarray(y_tr, dtype=np.int64)
        self.n_classes_ = int(len(np.unique(y_int)))
        x_np = self._featurize(df_tr, y_int, fit=True, seed=seed)

        is_sub = len(x_np) > self.max_points
        if is_sub:
            rng = np.random.RandomState(seed)
            sub = rng.choice(len(x_np), size=self.max_points, replace=False)
            x_fit = x_np[sub]
            y_fit = y_int[sub]
        else:
            x_fit = x_np
            y_fit = y_int

        xt = torch.from_numpy(x_fit).float().to(device)
        yt_cls = torch.from_numpy(y_fit).long().to(device)
        n_pts, dim = xt.shape
        # Centered one-hot targets for multi-class kernel ridge
        y_oh = F.one_hot(yt_cls, num_classes=self.n_classes_).float() - (1.0 / self.n_classes_)

        torch.manual_seed(seed)
        log_ls1 = nn.Parameter(torch.full((dim,), 0.5, device=device))
        log_sf1 = nn.Parameter(torch.tensor(0.0, device=device))
        log_ls2 = nn.Parameter(torch.full((dim,), -0.5, device=device))
        log_sf2 = nn.Parameter(torch.tensor(-0.5, device=device))
        log_lin = nn.Parameter(torch.tensor(-1.0, device=device))
        log_sn = nn.Parameter(torch.tensor(-0.5, device=device))
        log_scale = nn.Parameter(torch.tensor(1.5, device=device))

        params = [log_ls1, log_sf1, log_ls2, log_sf2, log_lin, log_sn, log_scale]
        opt = torch.optim.Adam(params, lr=lr)
        eye = torch.eye(n_pts, device=device)

        best_loss = float("inf")
        best_vals = [p.detach().clone() for p in params]

        for _ in range(steps):
            noise = torch.exp(2.0 * log_sn.clamp(-3.5, 2.5)) + 1e-3
            k_mat = self._kernel(xt, xt, log_ls1, log_sf1, log_ls2, log_sf2, log_lin) + noise * eye
            chol = torch.linalg.cholesky(k_mat)
            alpha = torch.cholesky_solve(y_oh, chol)
            k_inv_diag = torch.cholesky_inverse(chol).diagonal().clamp(min=1e-6).unsqueeze(-1)
            f_loo = y_oh - alpha / k_inv_diag
            logits_loo = f_loo * torch.exp(log_scale.clamp(-1.0, 3.0))
            prior_reg = 0.05 * ((log_ls1 - 0.5).pow(2).mean() + (log_ls2 + 0.5).pow(2).mean())
            loss = F.cross_entropy(logits_loo, yt_cls) + prior_reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            lv = float(loss.detach().item())
            if lv < best_loss:
                best_loss = lv
                best_vals = [p.detach().clone() for p in params]

        with torch.no_grad():
            for p, v in zip(params, best_vals):
                p.copy_(v)
            noise = torch.exp(2.0 * log_sn.clamp(-3.5, 2.5)) + 1e-3
            k_mat = self._kernel(xt, xt, log_ls1, log_sf1, log_ls2, log_sf2, log_lin) + noise * eye
            chol = torch.linalg.cholesky(k_mat)
            alpha = torch.cholesky_solve(y_oh, chol)
            k_inv_diag = torch.cholesky_inverse(chol).diagonal().clamp(min=1e-6).unsqueeze(-1)
            f_loo = y_oh - alpha / k_inv_diag
            logits_loo = f_loo * torch.exp(log_scale.clamp(-1.0, 3.0))
            probs_loo = F.softmax(logits_loo, dim=-1).cpu().numpy().astype(np.float32)

        self.x_train_ = x_fit
        self.alpha_ = alpha.cpu().numpy().astype(np.float32)
        self.log_ls1_ = log_ls1.detach().cpu().numpy().astype(np.float32)
        self.log_sf1_ = float(log_sf1.detach().cpu().item())
        self.log_ls2_ = log_ls2.detach().cpu().numpy().astype(np.float32)
        self.log_sf2_ = float(log_sf2.detach().cpu().item())
        self.log_lin_ = float(log_lin.detach().cpu().item())
        self.log_sn_ = float(log_sn.detach().cpu().item())
        self.log_scale_ = float(log_scale.detach().cpu().item())

        if not is_sub:
            log_p = np.log(np.clip(probs_loo, 1e-12, 1.0)).astype(np.float32)
            return self, {"probs": probs_loo, "logits": log_p}
        return self, self.predict(df_tr, device=device)

    @torch.no_grad()
    def predict(self, df: pd.DataFrame, device: torch.device | str = "cpu") -> dict[str, np.ndarray]:
        import torch.nn.functional as F

        assert self.x_train_ is not None and self.alpha_ is not None
        assert self.log_ls1_ is not None and self.log_ls2_ is not None
        x_np = self._featurize(df, fit=False)
        xe = torch.from_numpy(x_np).float().to(device)
        xt = torch.from_numpy(self.x_train_).float().to(device)
        alpha = torch.from_numpy(self.alpha_).float().to(device)
        log_ls1 = torch.from_numpy(self.log_ls1_).float().to(device)
        log_sf1 = torch.tensor(self.log_sf1_, dtype=torch.float32, device=device)
        log_ls2 = torch.from_numpy(self.log_ls2_).float().to(device)
        log_sf2 = torch.tensor(self.log_sf2_, dtype=torch.float32, device=device)
        log_lin = torch.tensor(self.log_lin_, dtype=torch.float32, device=device)
        scale = math.exp(max(-1.0, min(3.0, self.log_scale_)))

        ks = self._kernel(xe, xt, log_ls1, log_sf1, log_ls2, log_sf2, log_lin)
        logits = (ks @ alpha) * scale
        probs = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
        log_p = np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float32)
        return {"probs": probs, "logits": log_p}


class UniversalKrigingARDGP:
    """Semi-parametric Universal Kriging GP: Ridge-PLE explicit mean + Multi-Scale ARD GP residual.

    Combines a global convex additive/PLE linear mean function with a Multi-Scale Matérn-3/2 +
    Matérn-1/2 ARD Gaussian Process on the residuals (Rasmussen & Williams, 2006, Ch. 2.7).
    """

    def __init__(
        self,
        num_cols: list[str],
        cat_cols: list[str],
        n_bins: int = 24,
        max_points: int = 4000,
    ) -> None:
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.n_bins = int(n_bins)
        self.max_points = int(max_points)
        self.mean_fn_: RidgePLEHead | None = None
        self.res_gp_: MultiScaleARDGP | MixedMultiScaleARDGP | None = None

    def fit(
        self,
        df_tr: pd.DataFrame,
        y_tr: np.ndarray,
        *,
        steps: int = 200,
        lr: float = 0.05,
        device: torch.device | str = "cpu",
        seed: int = 42,
    ) -> UniversalKrigingARDGP:
        self.mean_fn_ = RidgePLEHead(self.num_cols, self.cat_cols, n_bins=self.n_bins).fit(df_tr, y_tr)
        m_tr = self.mean_fn_.predict(df_tr)["y_mean"]
        resid = (y_tr.astype(np.float32) - m_tr).astype(np.float32)
        if self.cat_cols:
            self.res_gp_ = MixedMultiScaleARDGP(
                self.num_cols, self.cat_cols, max_points=self.max_points
            ).fit(df_tr, resid, steps=steps, lr=lr, device=device, seed=seed)
        else:
            self.res_gp_ = MultiScaleARDGP(self.num_cols, max_points=self.max_points).fit(
                df_tr, resid, steps=steps, lr=lr, device=device, seed=seed
            )
        return self

    def predict(self, df: pd.DataFrame, device: torch.device | str = "cpu") -> dict[str, np.ndarray]:
        assert self.mean_fn_ is not None and self.res_gp_ is not None
        m = self.mean_fn_.predict(df)["y_mean"]
        r = self.res_gp_.predict(df, device=device)
        ym = (m + r["y_mean"]).astype(np.float32)
        qs = (r["quantiles"] + m[:, None]).astype(np.float32)
        return {"y_mean": ym, "quantiles": qs}


def fit_kfold_gp(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    universal_kriging: bool = False,
    n_bins: int = 24,
    max_points: int = 4000,
    steps: int = 200,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> tuple[list[Any], dict[str, np.ndarray]]:
    """Fit an unbiased K-fold GP ensemble (zero-mean or Universal Kriging) over shared splits."""
    models: list[Any] = []
    oof_ym = np.zeros(len(df_tr), dtype=np.float64)
    oof_q = np.zeros((len(df_tr), len(QUANTILES_9)), dtype=np.float64)

    for fi, (ti, vi) in enumerate(splits):
        df_ti = df_tr.iloc[ti].reset_index(drop=True)
        df_vi = df_tr.iloc[vi].reset_index(drop=True)
        y_ti = y_tr[ti]
        # Fast K-fold GP: full steps on fold 0, compact refinement on folds 1..K-1
        eff_steps = steps if fi == 0 else max(40, steps // 4)
        if universal_kriging:
            m: Any = UniversalKrigingARDGP(
                num_cols, cat_cols, n_bins=n_bins, max_points=max_points
            ).fit(df_ti, y_ti, steps=eff_steps, device=device, seed=seed + fi)
        elif cat_cols:
            m = MixedMultiScaleARDGP(num_cols, cat_cols, max_points=max_points).fit(
                df_ti, y_ti, steps=eff_steps, device=device, seed=seed + fi
            )
        else:
            m = MultiScaleARDGP(num_cols, max_points=max_points).fit(
                df_ti, y_ti, steps=eff_steps, device=device, seed=seed + fi
            )
        models.append(m)
        p = m.predict(df_vi, device=device)
        oof_ym[vi] = p["y_mean"]
        oof_q[vi] = p["quantiles"]

    return models, {"y_mean": oof_ym, "quantiles": oof_q}
