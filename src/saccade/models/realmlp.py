"""RealMLP: Pre-tuned neural network with learnable feature scaling, NTK layers, and OOF target encoding.

References
----------
- D. Holzmüller, L. Grinsztajn, I. Steinwart, "Better by Default: Strong Pre-Tuned
  MLPs and Boosted Trees on Tabular Data", NeurIPS 2024.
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
import torch.nn.functional as F
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..preprocessing import PLETabularPreprocessor
from ..quantiles import QUANTILES_9, reconstruct_quantiles_9
from .tabm import PeriodicEmbedding


class ScalingLayer(nn.Module):
    """Learnable per-feature diagonal scaling layer (RealMLP feature weighting)."""

    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class NTKLinear(nn.Module):
    """NTK-parameterized linear layer with ``1 / sqrt(in_features)`` forward scaling."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.inv_sqrt_d = 1.0 / math.sqrt(max(1, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.inv_sqrt_d, self.bias)


class ParametricActivation(nn.Module):
    """Smooth parametric activation interpolating between linear and SiLU or Mish."""

    def __init__(self, dim: int, activation: str = "silu") -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(dim))
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        act = F.mish(x) if self.activation == "mish" else F.silu(x)
        return x + self.alpha * (act - x)


class RealMLPNet(nn.Module):
    """RealMLP tabular neural network with ScalingLayer, NTKLinear, PLR, and multi-quantile head."""

    def __init__(
        self,
        in_dim: int,
        n_rg: int,
        *,
        task: str = "classification",
        n_classes: int = 2,
        hidden_dim: int = 256,
        n_layers: int = 3,
        dropout: float = 0.20,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.task = task
        self.n_classes = int(n_classes)
        self.activation = activation
        self.plr = PeriodicEmbedding(n_rg, n_freq=8, sigma=0.15)
        total_in = int(in_dim) + self.plr.out_dim
        self.in_norm = nn.LayerNorm(total_in)
        self.scale = ScalingLayer(total_in)
        self.in_proj = NTKLinear(total_in, hidden_dim)
        self.in_act = ParametricActivation(hidden_dim, activation=activation)
        self.in_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList()
        for _ in range(max(1, n_layers - 1)):
            self.blocks.append(
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    NTKLinear(hidden_dim, hidden_dim),
                    ParametricActivation(hidden_dim, activation=activation),
                    nn.Dropout(dropout),
                )
            )
        self.out_norm = nn.LayerNorm(hidden_dim)
        if task == "classification":
            self.head = NTKLinear(hidden_dim, n_classes)
        else:
            self.head_q = NTKLinear(hidden_dim, len(QUANTILES_9))
            self.head_mean = NTKLinear(hidden_dim, 1)

    def forward(self, x_dense: torch.Tensor, x_rg: torch.Tensor) -> dict[str, torch.Tensor]:
        if x_rg.shape[1] > 0:
            x = torch.cat([x_dense, self.plr(x_rg)], dim=-1)
        else:
            x = x_dense
        h = self.in_drop(self.in_act(self.in_proj(self.scale(self.in_norm(x)))))
        for blk in self.blocks:
            h = h + blk(h)
        h = self.out_norm(h)
        if self.task == "classification":
            return {"logits": self.head(h)}
        qs = reconstruct_quantiles_9(self.head_q(h))
        y_mean = self.head_mean(h).squeeze(-1)
        return {"quantiles": qs, "y_mean": y_mean}


def _fit_cat_te_ohe(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    cat_cols: list[str],
    *,
    task: str,
    n_classes: int,
    m_smooth: float = 10.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute leak-free OOF smoothed target encoding + low-cardinality one-hot for ``df_tr``."""
    if not cat_cols:
        return np.zeros((len(df_tr), 0), dtype=np.float32), {"cat_cols": []}

    parts: list[np.ndarray] = []
    full_encs: dict[str, Any] = {}
    if task == "classification":
        y_int = np.asarray(y_tr, dtype=np.int64)
        priors = np.bincount(y_int, minlength=n_classes).astype(np.float64)
        priors = priors / max(1.0, float(priors.sum()))
        prior_vec = priors[1:2] if n_classes == 2 else priors
        te_dim = 1 if n_classes == 2 else n_classes
        min_cls = int(np.bincount(y_int).min())
        splitter: Any = StratifiedKFold(n_splits=max(2, min(5, min_cls)), shuffle=True, random_state=seed)
        sp = list(splitter.split(df_tr, y_int))
        for c in cat_cols:
            s = df_tr[c].astype("object").fillna("__NA__").astype(str).to_numpy()
            oof = np.zeros((len(df_tr), te_dim), dtype=np.float32)
            for ti, vi in sp:
                y_ti, s_ti = y_int[ti], s[ti]
                emap: dict[str, np.ndarray] = {}
                for val in np.unique(s_ti):
                    mask = s_ti == val
                    cnt = float(mask.sum())
                    if n_classes == 2:
                        rate = (float((y_ti[mask] == 1).sum()) + m_smooth * prior_vec[0]) / (cnt + m_smooth)
                        emap[val] = np.array([rate], dtype=np.float32)
                    else:
                        cnts = np.bincount(y_ti[mask], minlength=n_classes).astype(np.float64)
                        emap[val] = ((cnts + m_smooth * priors) / (cnt + m_smooth)).astype(np.float32)
                for idx_v in vi:
                    oof[idx_v] = emap.get(s[idx_v], prior_vec.astype(np.float32))
            parts.append(oof)
            fmap: dict[str, np.ndarray] = {}
            for val in np.unique(s):
                mask = s == val
                cnt = float(mask.sum())
                if n_classes == 2:
                    rate = (float((y_int[mask] == 1).sum()) + m_smooth * prior_vec[0]) / (cnt + m_smooth)
                    fmap[str(val)] = np.array([rate], dtype=np.float32)
                else:
                    cnts = np.bincount(y_int[mask], minlength=n_classes).astype(np.float64)
                    fmap[str(val)] = ((cnts + m_smooth * priors) / (cnt + m_smooth)).astype(np.float32)
            full_encs[c] = fmap
        prior_default: Any = prior_vec.astype(np.float32)
    else:
        y_f = np.asarray(y_tr, dtype=np.float32)
        g_mean = float(np.mean(y_f))
        kf = KFold(n_splits=max(2, min(5, len(df_tr) // 10)), shuffle=True, random_state=seed)
        sp = list(kf.split(df_tr))
        for c in cat_cols:
            s = df_tr[c].astype("object").fillna("__NA__").astype(str).to_numpy()
            oof_r = np.full((len(df_tr), 1), g_mean, dtype=np.float32)
            for ti, vi in sp:
                grp = pd.DataFrame({"k": s[ti], "y": y_f[ti]}).groupby("k")["y"].agg(["count", "mean"])
                emap_r = ((grp["count"] * grp["mean"] + m_smooth * g_mean) / (grp["count"] + m_smooth)).to_dict()
                oof_r[vi, 0] = [emap_r.get(v, g_mean) for v in s[vi]]
            parts.append(oof_r)
            grp_all = pd.DataFrame({"k": s, "y": y_f}).groupby("k")["y"].agg(["count", "mean"])
            fmap_r = ((grp_all["count"] * grp_all["mean"] + m_smooth * g_mean) / (grp_all["count"] + m_smooth)).to_dict()
            full_encs[c] = {str(k): np.array([float(v)], dtype=np.float32) for k, v in fmap_r.items()}
        prior_default = np.array([g_mean], dtype=np.float32)

    low_cats = [c for c in cat_cols if df_tr[c].nunique(dropna=False) <= 16]
    ohe: OneHotEncoder | None = None
    if low_cats:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        parts.append(ohe.fit_transform(df_tr[low_cats].astype("object").fillna("__NA__").astype(str)).astype(np.float32))

    state = {
        "cat_cols": list(cat_cols),
        "full_encs": full_encs,
        "prior_default": prior_default,
        "low_cats": low_cats,
        "ohe": ohe,
    }
    return np.hstack(parts).astype(np.float32), state


def _transform_cat_te_ohe(df: pd.DataFrame, state: dict[str, Any]) -> np.ndarray:
    cat_cols = state["cat_cols"]
    if not cat_cols:
        return np.zeros((len(df), 0), dtype=np.float32)
    parts: list[np.ndarray] = []
    prior_default = state["prior_default"]
    for c in cat_cols:
        s = df[c].astype("object").fillna("__NA__").astype(str).to_numpy()
        fmap = state["full_encs"].get(c, {})
        parts.append(np.stack([fmap.get(v, prior_default) for v in s], axis=0))
    if state["low_cats"] and state["ohe"] is not None:
        parts.append(state["ohe"].transform(df[state["low_cats"]].astype("object").fillna("__NA__").astype(str)).astype(np.float32))
    return np.hstack(parts).astype(np.float32)


def _train_single_realmlp_fold(
    x_tr: np.ndarray,
    rg_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    rg_va: np.ndarray,
    y_va: np.ndarray,
    *,
    task: str,
    n_classes: int,
    hidden_dim: int = 256,
    n_layers: int = 3,
    dropout: float = 0.20,
    activation: str = "silu",
    lr: float = 2e-2,
    weight_decay: float | None = None,
    epochs: int = 100,
    patience: int = 18,
    batch_size: int = 64,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[RealMLPNet, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    eff_wd = weight_decay if weight_decay is not None else (2e-2 if len(y_tr) < 1500 else 1e-2)
    model = RealMLPNet(
        in_dim=x_tr.shape[1],
        n_rg=rg_tr.shape[1],
        task=task,
        n_classes=n_classes,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        dropout=dropout,
        activation=activation,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=eff_wd)
    warmup = 5
    def _lr_lambda(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, epochs - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    q_tensor = torch.tensor(QUANTILES_9, dtype=torch.float32, device=device)

    xt_tr = torch.from_numpy(x_tr).to(device)
    rgt_tr = torch.from_numpy(rg_tr).to(device)
    yt_tr = (
        torch.from_numpy(y_tr).long().to(device)
        if task == "classification"
        else torch.from_numpy(y_tr).float().to(device)
    )
    xt_va = torch.from_numpy(x_va).to(device)
    rgt_va = torch.from_numpy(rg_va).to(device)
    yt_va_cls = torch.from_numpy(y_va).long().to(device) if task == "classification" else None
    yt_va_reg = torch.from_numpy(y_va).float().to(device) if task != "classification" else None

    n = len(y_tr)
    best_loss = float("inf")
    top_states: list[tuple[float, dict[str, torch.Tensor]]] = []
    no_imp = 0

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 2:
                continue
            out = model(xt_tr[idx], rgt_tr[idx])
            if task == "classification":
                loss = F.cross_entropy(out["logits"], yt_tr[idx], label_smoothing=0.05)
            else:
                diff = yt_tr[idx].unsqueeze(-1) - out["quantiles"]
                pinball = torch.maximum(q_tensor.unsqueeze(0) * diff, (q_tensor.unsqueeze(0) - 1.0) * diff).mean()
                loss_pt = 0.70 * F.mse_loss(out["y_mean"], yt_tr[idx]) + 0.30 * F.smooth_l1_loss(
                    out["y_mean"], yt_tr[idx], beta=0.5
                )
                loss = 0.55 * pinball + 0.45 * loss_pt
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_out = model(xt_va, rgt_va)
            if task == "classification":
                assert yt_va_cls is not None
                va_loss = float(F.cross_entropy(va_out["logits"], yt_va_cls).item())
            else:
                assert yt_va_reg is not None
                va_loss = float(torch.sqrt(F.mse_loss(va_out["y_mean"], yt_va_reg)).item())

        if len(top_states) < 3 or va_loss < top_states[-1][0]:
            st = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()}
            top_states.append((va_loss, st))
            top_states.sort(key=lambda x: x[0])
            top_states = top_states[:3]

        if va_loss < best_loss - 1e-4:
            best_loss = va_loss
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if top_states:
        avg_state = {
            k_: torch.stack([s[k_].float() for _, s in top_states], dim=0).mean(dim=0).to(top_states[0][1][k_].dtype)
            for k_ in top_states[0][1]
        }
        model.load_state_dict(avg_state)
    model.eval()
    return model, best_loss


def fit_realmlp_ensemble(
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    *,
    task: str = "classification",
    n_classes: int = 2,
    n_folds: int = 5,
    n_bins: int = 24,
    splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
    hidden_dim: int = 256,
    n_layers: int = 3,
    dropout: float = 0.20,
    activation: str = "silu",
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Train a K-fold RealMLP ensemble on 100% of ``df_train`` and return OOF predictions."""
    prep = PLETabularPreprocessor(num_cols, cat_cols, n_bins=n_bins).fit(df_train)
    f_all = prep.transform(df_train)
    cat_te_all, cat_state = _fit_cat_te_ohe(
        df_train, y_train, cat_cols, task=task, n_classes=n_classes, seed=seed
    )

    dense_parts: list[np.ndarray] = []
    if f_all["x_ple"].shape[1] > 0:
        dense_parts.append(f_all["x_ple"])
    if f_all["x_rz"].shape[1] > 0:
        dense_parts.append(f_all["x_rz"])
    if cat_te_all.shape[1] > 0:
        dense_parts.append(cat_te_all)
    x_dense_raw = np.hstack(dense_parts).astype(np.float32) if dense_parts else np.zeros((len(df_train), 1), dtype=np.float32)
    scaler = StandardScaler().fit(x_dense_raw)
    x_dense = np.clip(scaler.transform(x_dense_raw), -6.0, 6.0).astype(np.float32)
    x_rg = f_all["x_rg"].astype(np.float32)

    if splits is None:
        if task == "classification":
            min_cls = int(np.bincount(y_train).min())
            eff_folds = max(2, min(n_folds, min_cls))
            splits = list(StratifiedKFold(n_splits=eff_folds, shuffle=True, random_state=seed).split(df_train, y_train))
        else:
            eff_folds = max(2, min(n_folds, len(df_train) // 4))
            splits = list(KFold(n_splits=eff_folds, shuffle=True, random_state=seed).split(df_train))

    models: list[RealMLPNet] = []
    oof_probs = np.zeros((len(df_train), n_classes), dtype=np.float32) if task == "classification" else None
    oof_ym = np.zeros((len(df_train),), dtype=np.float32) if task == "regression" else None
    oof_q = np.zeros((len(df_train), len(QUANTILES_9)), dtype=np.float32) if task == "regression" else None

    for fi, (ti, vi) in enumerate(splits):
        m, _ = _train_single_realmlp_fold(
            x_dense[ti],
            x_rg[ti],
            y_train[ti],
            x_dense[vi],
            x_rg[vi],
            y_train[vi],
            task=task,
            n_classes=n_classes,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            dropout=dropout,
            activation=activation,
            seed=seed + fi * 29,
            device=device,
        )
        models.append(m)
        with torch.no_grad():
            out = m(torch.from_numpy(x_dense[vi]).to(device), torch.from_numpy(x_rg[vi]).to(device))
            if task == "classification" and oof_probs is not None:
                oof_probs[vi] = F.softmax(out["logits"], dim=-1).cpu().numpy().astype(np.float32)
            elif oof_ym is not None and oof_q is not None:
                oof_ym[vi] = out["y_mean"].cpu().numpy().astype(np.float32)
                oof_q[vi] = out["quantiles"].cpu().numpy().astype(np.float32)

    if task == "classification":
        assert oof_probs is not None
        oof_pred = {"probs": oof_probs, "logits": np.log(np.clip(oof_probs, 1e-12, 1.0)).astype(np.float32)}
    else:
        assert oof_ym is not None and oof_q is not None
        oof_pred = {"y_mean": oof_ym, "quantiles": oof_q}

    return {
        "prep": prep,
        "cat_state": cat_state,
        "scaler": scaler,
        "models": models,
        "oof_pred": oof_pred,
        "config": {
            "task": task,
            "n_classes": n_classes,
            "in_dim": int(x_dense.shape[1]),
            "n_rg": int(x_rg.shape[1]),
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "dropout": dropout,
            "activation": activation,
        },
    }


@torch.no_grad()
def predict_realmlp_ensemble(
    ens: dict[str, Any],
    df: pd.DataFrame,
    device: torch.device | str = "cpu",
) -> dict[str, np.ndarray]:
    """Run inference with a fitted RealMLP ensemble on ``df``."""
    f = ens["prep"].transform(df)
    cat_te = _transform_cat_te_ohe(df, ens["cat_state"])
    parts: list[np.ndarray] = []
    if f["x_ple"].shape[1] > 0:
        parts.append(f["x_ple"])
    if f["x_rz"].shape[1] > 0:
        parts.append(f["x_rz"])
    if cat_te.shape[1] > 0:
        parts.append(cat_te)
    x_raw = np.hstack(parts).astype(np.float32) if parts else np.zeros((len(df), 1), dtype=np.float32)
    x_dense = np.clip(ens["scaler"].transform(x_raw), -6.0, 6.0).astype(np.float32)
    xt = torch.from_numpy(x_dense).to(device)
    rgt = torch.from_numpy(f["x_rg"].astype(np.float32)).to(device)

    task = ens["config"]["task"]
    if task == "classification":
        probs = np.mean(
            [F.softmax(m(xt, rgt)["logits"], dim=-1).cpu().numpy() for m in ens["models"]],
            axis=0,
        ).astype(np.float32)
        return {"probs": probs, "logits": np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float32)}

    outs = [m(xt, rgt) for m in ens["models"]]
    ym = np.mean([o["y_mean"].cpu().numpy() for o in outs], axis=0).astype(np.float32)
    qs = np.mean([o["quantiles"].cpu().numpy() for o in outs], axis=0).astype(np.float32)
    return {"y_mean": ym, "quantiles": qs}


def serialize_realmlp_ensemble(ens: dict[str, Any]) -> dict[str, Any]:
    """Serialize a fitted RealMLP ensemble to a CPU-safe state dictionary."""
    return {
        "prep": ens["prep"].to_state_dict(),
        "cat_state": ens["cat_state"],
        "scaler": ens["scaler"],
        "config": ens["config"],
        "models_state": [{k: v.cpu() for k, v in m.state_dict().items()} for m in ens["models"]],
    }


def deserialize_realmlp_ensemble(d: dict[str, Any], device: torch.device | str = "cpu") -> dict[str, Any]:
    """Restore a serialized RealMLP ensemble onto ``device``."""
    prep = PLETabularPreprocessor.from_state_dict(d["prep"])
    cfg = d["config"]
    models: list[RealMLPNet] = []
    for st in d["models_state"]:
        m = RealMLPNet(
            in_dim=cfg["in_dim"],
            n_rg=cfg["n_rg"],
            task=cfg["task"],
            n_classes=cfg["n_classes"],
            hidden_dim=cfg["hidden_dim"],
            n_layers=cfg["n_layers"],
            dropout=cfg["dropout"],
            activation=cfg.get("activation", "silu"),
        ).to(device)
        m.load_state_dict(st)
        m.eval()
        models.append(m)
    return {
        "prep": prep,
        "cat_state": d["cat_state"],
        "scaler": d["scaler"],
        "config": cfg,
        "models": models,
    }
