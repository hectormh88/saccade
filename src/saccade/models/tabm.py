"""TabM (BatchEnsemble MLP) with Piecewise Linear Embeddings (PLE), periodic embeddings, and gated fusion.

References
----------
- Y. Gorishniy, A. Kotelnikov, A. Babenko, "TabM: Advancing Tabular Deep Learning
  with Parameter-Efficient Ensembling", ICLR 2025.
- Y. Wen, D. Tran, J. Ba, "BatchEnsemble: An Alternative Approach to Efficient
  Ensemble and Lifelong Learning", ICLR 2020.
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
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ..preprocessing import CategoricalTEOHEEncoder, PLETabularPreprocessor
from ..quantiles import QUANTILES_9, reconstruct_quantiles_9


class PeriodicEmbedding(nn.Module):
    """PLR Fourier periodic embeddings for continuous numeric features."""

    def __init__(self, n_features: int, n_freq: int = 12, sigma: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.n_freq = n_freq
        if n_features > 0:
            self.freqs = nn.Parameter(torch.randn(n_features, n_freq) * sigma)
        else:
            self.register_parameter("freqs", None)

    @property
    def out_dim(self) -> int:
        return self.n_features * self.n_freq * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_features == 0:
            return x.new_zeros((x.shape[0], 0))
        proj = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        out = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return out.reshape(x.shape[0], -1)


class BatchEnsembleLinear(nn.Module):
    """TabM BatchEnsemble linear layer: ``k`` implicit ensemble members sharing weights ``W``."""

    def __init__(self, in_features: int, out_features: int, k: int = 16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.k = k

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        self.r = nn.Parameter(torch.ones(k, in_features) + 0.1 * torch.randn(k, in_features))
        self.s = nn.Parameter(torch.ones(k, out_features) + 0.1 * torch.randn(k, out_features))
        self.bias = nn.Parameter(torch.zeros(k, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x * self.r.unsqueeze(0)
        h = F.linear(h, self.weight)
        return h * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class TabMBlock(nn.Module):
    """Pre-norm residual BatchEnsemble MLP block."""

    def __init__(self, dim: int, k: int = 16, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = BatchEnsembleLinear(dim, dim, k=k)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(F.silu(self.fc1(self.norm(x))))


class TabMNet(nn.Module):
    """TabM neural network combining PLE + PLR + categorical embeddings + optional gated backbone PCA."""

    def __init__(
        self,
        ple_dim: int,
        n_rg: int,
        n_rz: int,
        cat_cardinalities: list[int],
        *,
        task: str = "classification",
        n_classes: int = 2,
        llm_dim: int = 0,
        d_model: int = 256,
        n_blocks: int = 3,
        k: int = 16,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.task = task
        self.n_classes = n_classes
        self.k = k
        self.llm_dim = llm_dim

        self.plr = PeriodicEmbedding(n_rg, n_freq=12, sigma=0.1)
        self.cat_embs = nn.ModuleList(
            [nn.Embedding(c, min(16, max(4, (c + 1) // 2))) for c in cat_cardinalities]
        )
        cat_dim = sum(e.embedding_dim for e in self.cat_embs)
        tab_dim = ple_dim + self.plr.out_dim + n_rz + cat_dim

        self.tab_norm = nn.LayerNorm(tab_dim) if tab_dim > 0 else None
        if llm_dim > 0:
            self.llm_branch: nn.Module | None = nn.Sequential(
                nn.LayerNorm(llm_dim),
                nn.Dropout(dropout),
                nn.Linear(llm_dim, 64),
                nn.SiLU(),
            )
            self.llm_gate: nn.Parameter | None = nn.Parameter(torch.tensor(0.25))
            in_dim = tab_dim + 64
        else:
            self.llm_branch = None
            self.llm_gate = None
            in_dim = tab_dim

        self.in_proj = BatchEnsembleLinear(in_dim, d_model, k=k)
        self.in_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TabMBlock(d_model, k=k, dropout=dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d_model)

        if task == "classification":
            self.head = BatchEnsembleLinear(d_model, n_classes, k=k)
        else:
            self.head_q = BatchEnsembleLinear(d_model, len(QUANTILES_9), k=k)
            self.head_mean = BatchEnsembleLinear(d_model, 1, k=k)

    def forward(
        self,
        x_ple: torch.Tensor,
        x_rg: torch.Tensor,
        x_rz: torch.Tensor,
        x_cat: torch.Tensor,
        h_llm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        tab_parts: list[torch.Tensor] = []
        if x_ple.shape[1] > 0:
            tab_parts.append(x_ple)
        if x_rg.shape[1] > 0:
            tab_parts.append(self.plr(x_rg))
        if x_rz.shape[1] > 0:
            tab_parts.append(x_rz)
        if self.cat_embs:
            tab_parts.extend([emb(x_cat[:, j]) for j, emb in enumerate(self.cat_embs)])

        final_parts: list[torch.Tensor] = []
        if tab_parts:
            x_tab = torch.cat(tab_parts, dim=-1)
            assert self.tab_norm is not None
            final_parts.append(self.tab_norm(x_tab))
        if self.llm_branch is not None:
            assert h_llm is not None and self.llm_gate is not None
            final_parts.append(self.llm_gate * self.llm_branch(h_llm))

        x = torch.cat(final_parts, dim=-1)
        x = x.unsqueeze(1).expand(-1, self.k, -1)
        h = self.in_drop(F.silu(self.in_proj(x)))
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)

        if self.task == "classification":
            return {"logits": self.head(h)}

        qs = reconstruct_quantiles_9(self.head_q(h))
        y_mean = self.head_mean(h).squeeze(-1)
        return {"quantiles": qs, "y_mean": y_mean}


def _tabm_reg_loss(
    quantiles: torch.Tensor,
    y_mean: torch.Tensor,
    y: torch.Tensor,
    q_tensor: torch.Tensor,
) -> torch.Tensor:
    y_exp = y.view(-1, 1, 1)
    diff = y_exp - quantiles
    pinball = torch.maximum(q_tensor.view(1, 1, -1) * diff, (q_tensor.view(1, 1, -1) - 1.0) * diff)
    loss_q = pinball.mean()

    y_k = y.view(-1, 1).expand_as(y_mean)
    loss_pt = 0.70 * F.mse_loss(y_mean, y_k) + 0.30 * F.smooth_l1_loss(y_mean, y_k, beta=0.5)
    return 0.55 * loss_q + 0.45 * loss_pt


def _tabm_cls_loss(logits: torch.Tensor, y: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    bsz, k, n_cls = logits.shape
    y_k = y.unsqueeze(1).expand(bsz, k).reshape(-1)
    return F.cross_entropy(logits.reshape(bsz * k, n_cls), y_k, label_smoothing=label_smoothing)


@torch.no_grad()
def predict_tabm(
    model: TabMNet,
    feats: dict[str, Any],
    h_llm: np.ndarray | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Run batched inference with a single fitted :class:`TabMNet` fold model."""
    model.eval()
    n = len(feats["x_ple"])
    if model.task == "classification":
        probs_list: list[np.ndarray] = []
        for i in range(0, n, batch_size):
            sl = slice(i, i + batch_size)
            out = model(
                torch.from_numpy(feats["x_ple"][sl]).to(device),
                torch.from_numpy(feats["x_rg"][sl]).to(device),
                torch.from_numpy(feats["x_rz"][sl]).to(device),
                torch.from_numpy(feats["x_cat"][sl]).to(device),
                torch.from_numpy(h_llm[sl]).to(device) if h_llm is not None else None,
            )
            probs = F.softmax(out["logits"], dim=-1).mean(dim=1)
            probs_list.append(probs.cpu().numpy())
        probs_all = np.concatenate(probs_list, axis=0)
        log_probs = np.log(np.clip(probs_all, 1e-12, 1.0)).astype(np.float32)
        return {"probs": probs_all.astype(np.float32), "logits": log_probs}

    q_list, m_list = [], []
    for i in range(0, n, batch_size):
        sl = slice(i, i + batch_size)
        out = model(
            torch.from_numpy(feats["x_ple"][sl]).to(device),
            torch.from_numpy(feats["x_rg"][sl]).to(device),
            torch.from_numpy(feats["x_rz"][sl]).to(device),
            torch.from_numpy(feats["x_cat"][sl]).to(device),
            torch.from_numpy(h_llm[sl]).to(device) if h_llm is not None else None,
        )
        q_list.append(out["quantiles"].mean(dim=1).cpu().numpy())
        m_list.append(out["y_mean"].mean(dim=1).cpu().numpy())
    return {
        "quantiles": np.concatenate(q_list, axis=0).astype(np.float32),
        "y_mean": np.concatenate(m_list, axis=0).astype(np.float32),
    }


def _train_single_tabm_fold(
    feats_tr: dict[str, Any],
    y_tr: np.ndarray,
    feats_va: dict[str, Any],
    y_va: np.ndarray,
    h_tr: np.ndarray | None,
    h_va: np.ndarray | None,
    cat_cardinalities: list[int],
    task: str,
    n_classes: int,
    d_model: int = 256,
    n_blocks: int = 3,
    k: int = 16,
    dropout: float = 0.15,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    epochs: int = 120,
    patience: int = 18,
    batch_size: int = 64,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[TabMNet, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    llm_dim = 0 if h_tr is None else h_tr.shape[1]
    model = TabMNet(
        ple_dim=feats_tr["x_ple"].shape[1],
        n_rg=feats_tr["x_rg"].shape[1],
        n_rz=feats_tr["x_rz"].shape[1],
        cat_cardinalities=cat_cardinalities,
        task=task,
        n_classes=n_classes,
        llm_dim=llm_dim,
        d_model=d_model,
        n_blocks=n_blocks,
        k=k,
        dropout=dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    q_tensor = torch.tensor(QUANTILES_9, dtype=torch.float32, device=device)

    # Pre-move entire fold tensors to device once (eliminates per-batch CPU->GPU transfers)
    tr_ple = torch.from_numpy(feats_tr["x_ple"]).to(device)
    tr_rg = torch.from_numpy(feats_tr["x_rg"]).to(device)
    tr_rz = torch.from_numpy(feats_tr["x_rz"]).to(device)
    tr_cat = torch.from_numpy(feats_tr["x_cat"]).to(device)
    tr_h = torch.from_numpy(h_tr).to(device) if h_tr is not None else None
    tr_y = (
        torch.from_numpy(y_tr).long().to(device)
        if task == "classification"
        else torch.from_numpy(y_tr).float().to(device)
    )

    va_ple = torch.from_numpy(feats_va["x_ple"]).to(device)
    va_rg = torch.from_numpy(feats_va["x_rg"]).to(device)
    va_rz = torch.from_numpy(feats_va["x_rz"]).to(device)
    va_cat = torch.from_numpy(feats_va["x_cat"]).to(device)
    va_h = torch.from_numpy(h_va).to(device) if h_va is not None else None
    va_y_cls = torch.from_numpy(y_va).long().to(device) if task == "classification" else None
    va_y_reg = torch.from_numpy(y_va).float().to(device) if task != "classification" else None

    n = len(y_tr)
    best_loss = float("inf")
    top_states: list[tuple[float, dict[str, torch.Tensor]]] = []
    no_imp = 0
    label_smooth = 0.05 if task == "classification" else 0.0

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 2:
                continue
            out = model(
                tr_ple[idx],
                tr_rg[idx],
                tr_rz[idx],
                tr_cat[idx],
                tr_h[idx] if tr_h is not None else None,
            )
            if task == "classification":
                loss = _tabm_cls_loss(out["logits"], tr_y[idx], label_smoothing=label_smooth)
            else:
                loss = _tabm_reg_loss(out["quantiles"], out["y_mean"], tr_y[idx], q_tensor)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_out = model(va_ple, va_rg, va_rz, va_cat, va_h)
            if task == "classification":
                assert va_y_cls is not None
                va_probs = F.softmax(va_out["logits"], dim=-1).mean(dim=1)
                va_loss = float(F.nll_loss(torch.log(va_probs.clamp(min=1e-12)), va_y_cls).item())
            else:
                assert va_y_reg is not None
                va_ym = va_out["y_mean"].mean(dim=1)
                va_loss = float(torch.sqrt(F.mse_loss(va_ym, va_y_reg)).item())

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


def fit_tabm_ensemble(
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    df_eval: pd.DataFrame | None,
    num_cols: list[str],
    cat_cols: list[str],
    *,
    task: str = "classification",
    n_classes: int = 2,
    h_train: np.ndarray | None = None,
    h_eval: np.ndarray | None = None,
    pca_dim: int = 32,
    n_folds: int = 5,
    n_bins: int = 24,
    splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
    d_model: int = 256,
    n_blocks: int = 3,
    k: int = 16,
    dropout: float = 0.15,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Train a K-fold TabM-PLE ensemble strictly on ``df_train`` and return OOF (+ optional eval) predictions."""
    prep = PLETabularPreprocessor(num_cols, cat_cols, n_bins=n_bins).fit(df_train)
    feats_tr_all = prep.transform(df_train)
    feats_ev_all = prep.transform(df_eval) if df_eval is not None else None

    cat_enc: CategoricalTEOHEEncoder | None = None
    if cat_cols:
        cat_enc = CategoricalTEOHEEncoder(cat_cols, task=task, n_classes=n_classes)
        te_tr = cat_enc.fit_transform(df_train, y_train, seed=seed)
        if te_tr.shape[1] > 0:
            feats_tr_all["x_rz"] = (
                np.hstack([feats_tr_all["x_rz"], te_tr]).astype(np.float32)
                if feats_tr_all["x_rz"].shape[1] > 0
                else te_tr
            )
            if feats_ev_all is not None and df_eval is not None:
                te_ev = cat_enc.transform(df_eval)
                feats_ev_all["x_rz"] = (
                    np.hstack([feats_ev_all["x_rz"], te_ev]).astype(np.float32)
                    if feats_ev_all["x_rz"].shape[1] > 0
                    else te_ev
                )

    scaler_h: StandardScaler | None = None
    pca_h: PCA | None = None
    if h_train is not None and h_train.shape[1] > 0:
        scaler_h = StandardScaler().fit(h_train)
        h_tr_s = scaler_h.transform(h_train)
        eff_pca = min(pca_dim, h_tr_s.shape[1], max(2, len(df_train) // 4))
        pca_h = PCA(n_components=eff_pca, whiten=True, random_state=seed).fit(h_tr_s)
        h_tr_p = np.clip(pca_h.transform(h_tr_s), -5.0, 5.0).astype(np.float32)
        h_ev_p = (
            np.clip(pca_h.transform(scaler_h.transform(h_eval)), -5.0, 5.0).astype(np.float32)
            if h_eval is not None
            else None
        )
    else:
        h_tr_p = None
        h_ev_p = None

    if splits is None:
        if task == "classification":
            min_cls = int(np.bincount(y_train).min())
            eff_folds = max(2, min(n_folds, min_cls))
            splitter: Any = StratifiedKFold(n_splits=eff_folds, shuffle=True, random_state=seed)
            splits = list(splitter.split(df_train, y_train))
        else:
            eff_folds = max(2, min(n_folds, len(df_train) // 4))
            splitter = KFold(n_splits=eff_folds, shuffle=True, random_state=seed)
            splits = list(splitter.split(df_train))

    models: list[TabMNet] = []
    fold_losses: list[float] = []
    ev_preds: list[dict[str, np.ndarray]] = []
    oof_probs = np.zeros((len(df_train), n_classes), dtype=np.float32) if task == "classification" else None
    oof_ym = np.zeros((len(df_train),), dtype=np.float32) if task == "regression" else None
    oof_q = np.zeros((len(df_train), 9), dtype=np.float32) if task == "regression" else None

    for fi, (ti, vi) in enumerate(splits):
        f_tr = {key: val[ti] for key, val in feats_tr_all.items() if key != "ple_list"}
        f_va = {key: val[vi] for key, val in feats_tr_all.items() if key != "ple_list"}
        ht = h_tr_p[ti] if h_tr_p is not None else None
        hv = h_tr_p[vi] if h_tr_p is not None else None
        m, vl = _train_single_tabm_fold(
            f_tr,
            y_train[ti],
            f_va,
            y_train[vi],
            ht,
            hv,
            prep.cat_cardinalities_,
            task=task,
            n_classes=n_classes,
            d_model=d_model,
            n_blocks=n_blocks,
            k=k,
            dropout=dropout,
            seed=seed + fi * 17,
            device=device,
        )
        models.append(m)
        fold_losses.append(vl)
        va_p = predict_tabm(m, f_va, hv, device=device)
        if task == "classification" and oof_probs is not None:
            oof_probs[vi] = va_p["probs"]
        elif oof_ym is not None and oof_q is not None:
            oof_ym[vi] = va_p["y_mean"]
            oof_q[vi] = va_p["quantiles"]
        if feats_ev_all is not None:
            ev_preds.append(predict_tabm(m, feats_ev_all, h_ev_p, device=device))

    eval_pred: dict[str, np.ndarray] | None = None
    if task == "classification":
        if ev_preds:
            probs = np.mean([p["probs"] for p in ev_preds], axis=0).astype(np.float32)
            logits = np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float32)
            eval_pred = {"probs": probs, "logits": logits}
        assert oof_probs is not None
        oof_pred = {"probs": oof_probs, "logits": np.log(np.clip(oof_probs, 1e-12, 1.0)).astype(np.float32)}
    else:
        if ev_preds:
            qs = np.mean([p["quantiles"] for p in ev_preds], axis=0).astype(np.float32)
            ym = np.mean([p["y_mean"] for p in ev_preds], axis=0).astype(np.float32)
            eval_pred = {"quantiles": qs, "y_mean": ym}
        assert oof_ym is not None and oof_q is not None
        oof_pred = {"y_mean": oof_ym, "quantiles": oof_q}

    return {
        "prep": prep,
        "cat_enc": cat_enc,
        "scaler_h": scaler_h,
        "pca_h": pca_h,
        "models": models,
        "fold_losses": fold_losses,
        "eval_pred": eval_pred,
        "oof_pred": oof_pred,
        "config": {
            "task": task,
            "n_classes": n_classes,
            "d_model": d_model,
            "n_blocks": n_blocks,
            "k": k,
            "dropout": dropout,
            "llm_dim": 0 if h_tr_p is None else int(h_tr_p.shape[1]),
            "n_rz": int(feats_tr_all["x_rz"].shape[1]),
        },
    }


@torch.no_grad()
def predict_tabm_ensemble(
    ens: dict[str, Any],
    df: pd.DataFrame,
    h_llm: np.ndarray | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, np.ndarray]:
    """Run inference with a fitted TabM ensemble on ``df``."""
    feats = ens["prep"].transform(df)
    cat_enc = ens.get("cat_enc")
    if cat_enc is not None and cat_enc.out_dim_ > 0:
        te = cat_enc.transform(df)
        feats["x_rz"] = (
            np.hstack([feats["x_rz"], te]).astype(np.float32)
            if feats["x_rz"].shape[1] > 0
            else te
        )
    if ens["scaler_h"] is not None and ens["pca_h"] is not None and h_llm is not None:
        h_p = np.clip(ens["pca_h"].transform(ens["scaler_h"].transform(h_llm)), -5.0, 5.0).astype(np.float32)
    else:
        h_p = None
    preds = [predict_tabm(m, feats, h_p, device=device) for m in ens["models"]]
    if ens["config"]["task"] == "classification":
        probs = np.mean([p["probs"] for p in preds], axis=0).astype(np.float32)
        logits = np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float32)
        return {"probs": probs, "logits": logits}
    qs = np.mean([p["quantiles"] for p in preds], axis=0).astype(np.float32)
    ym = np.mean([p["y_mean"] for p in preds], axis=0).astype(np.float32)
    return {"quantiles": qs, "y_mean": ym}


def serialize_tabm_ensemble(ens: dict[str, Any]) -> dict[str, Any]:
    """Serialize a fitted TabM ensemble to a CPU-safe state dictionary."""
    return {
        "prep": ens["prep"].to_state_dict(),
        "cat_enc": ens.get("cat_enc"),
        "scaler_h": ens["scaler_h"],
        "pca_h": ens["pca_h"],
        "config": ens["config"],
        "models_state": [{k: v.cpu() for k, v in m.state_dict().items()} for m in ens["models"]],
        "fold_losses": ens["fold_losses"],
    }


def deserialize_tabm_ensemble(d: dict[str, Any], device: torch.device | str = "cpu") -> dict[str, Any]:
    """Restore a serialized TabM ensemble onto ``device``."""
    prep = PLETabularPreprocessor.from_state_dict(d["prep"])
    cfg = d["config"]
    models: list[TabMNet] = []
    n_rg = len(prep.num_cols)
    n_rz = int(cfg.get("n_rz", len(prep.num_cols) * 3 + len(prep.cat_cols)))
    for st in d["models_state"]:
        m = TabMNet(
            ple_dim=prep.ple_dim_,
            n_rg=n_rg,
            n_rz=n_rz,
            cat_cardinalities=prep.cat_cardinalities_,
            task=cfg["task"],
            n_classes=cfg["n_classes"],
            llm_dim=cfg["llm_dim"],
            d_model=cfg["d_model"],
            n_blocks=cfg["n_blocks"],
            k=cfg["k"],
            dropout=cfg["dropout"],
        ).to(device)
        m.load_state_dict(st)
        m.eval()
        models.append(m)
    return {
        "prep": prep,
        "cat_enc": d.get("cat_enc"),
        "scaler_h": d["scaler_h"],
        "pca_h": d["pca_h"],
        "config": cfg,
        "models": models,
        "fold_losses": d.get("fold_losses", []),
    }
