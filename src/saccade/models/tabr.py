"""TabR: Pure-neural retrieval-augmented tabular network.

References
----------
- Y. Gorishniy, I. Rubachev, N. Kartashev, D. Shlenskii, A. Kotelnikov, A. Babenko,
  "TabR: Tabular Deep Learning Meets Nearest Neighbors", ICLR 2024.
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
from .tabm import PeriodicEmbedding


class TabRNet(nn.Module):
    """Differentiable k-NN retrieval-augmented tabular neural network.

    Encodes each row into a latent representation ``x`` via PLE + multi-scale PLR + categorical
    embeddings, retrieves its ``top_k`` nearest training neighbors in learned key space, and
    fuses a residual value projection of neighbor labels/deltas into the prediction head.
    """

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
        d_main: int = 192,
        top_k: int = 32,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.task = task
        self.n_classes = n_classes
        self.d_main = d_main
        self.top_k = top_k
        self.llm_dim = llm_dim

        self.plr_lo = PeriodicEmbedding(n_rg, n_freq=8, sigma=0.05)
        self.plr_hi = PeriodicEmbedding(n_rg, n_freq=8, sigma=0.30)
        self.cat_embs = nn.ModuleList(
            [nn.Embedding(c, min(16, max(4, (c + 1) // 2))) for c in cat_cardinalities]
        )
        cat_dim = sum(e.embedding_dim for e in self.cat_embs)
        tab_dim = ple_dim + self.plr_lo.out_dim + self.plr_hi.out_dim + n_rz + cat_dim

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

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, d_main),
            nn.LayerNorm(d_main),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_main, d_main),
        )
        self.key_proj = nn.Linear(d_main, d_main, bias=False)
        self.key_norm = nn.LayerNorm(d_main)
        self.ctx_drop = nn.Dropout(dropout)

        if task == "classification":
            self.y_emb: nn.Module = nn.Embedding(n_classes, d_main)
        else:
            self.y_emb = nn.Linear(1, d_main)

        self.val_T = nn.Sequential(
            nn.Linear(d_main, d_main),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_main, d_main, bias=False),
        )
        self.pred_block = nn.Sequential(
            nn.LayerNorm(d_main),
            nn.Linear(d_main, d_main),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_main, d_main),
        )
        self.out_norm = nn.LayerNorm(d_main)
        if task == "classification":
            self.head = nn.Linear(d_main, n_classes)
        else:
            self.head_q = nn.Linear(d_main, len(QUANTILES_9))
            self.head_mean = nn.Linear(d_main, 1)

    def encode(
        self,
        x_ple: torch.Tensor,
        x_rg: torch.Tensor,
        x_rz: torch.Tensor,
        x_cat: torch.Tensor,
        h_llm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tab_parts: list[torch.Tensor] = []
        if x_ple.shape[1] > 0:
            tab_parts.append(x_ple)
        if x_rg.shape[1] > 0:
            tab_parts.append(self.plr_lo(x_rg))
            tab_parts.append(self.plr_hi(x_rg))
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

        return self.encoder(torch.cat(final_parts, dim=-1))

    def keys(self, x_enc: torch.Tensor) -> torch.Tensor:
        return self.key_norm(self.key_proj(x_enc))

    def forward_with_context(
        self,
        q_enc: torch.Tensor,
        c_enc: torch.Tensor,
        c_y: torch.Tensor,
        *,
        exclude_self_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        q_k = self.keys(q_enc)
        c_k = self.keys(c_enc)
        dists = torch.cdist(q_k, c_k, p=2.0) ** 2
        if exclude_self_idx is not None:
            dists.scatter_(1, exclude_self_idx.unsqueeze(1), 1e9)

        k_eff = min(self.top_k, c_k.shape[0] - (1 if exclude_self_idx is not None else 0))
        k_eff = max(1, k_eff)
        top_d, top_idx = torch.topk(dists, k=k_eff, dim=1, largest=False)
        attn = F.softmax(-top_d / math.sqrt(self.d_main), dim=1)
        attn_drop = self.ctx_drop(attn)

        nb_k = c_k[top_idx]
        if self.task == "classification":
            nb_y = self.y_emb(c_y[top_idx].long())
        else:
            nb_y = self.y_emb(c_y[top_idx].float().unsqueeze(-1))

        vals = nb_y + self.val_T(q_k.unsqueeze(1) - nb_k)
        ctx = (attn_drop.unsqueeze(-1) * vals).sum(dim=1)

        h = q_enc + ctx
        h = self.out_norm(h + self.pred_block(h))

        if self.task == "classification":
            return {"logits": self.head(h)}
        qs = reconstruct_quantiles_9(self.head_q(h))
        y_mean = self.head_mean(h).squeeze(-1)
        return {"quantiles": qs, "y_mean": y_mean}


def _tabr_reg_loss(
    quantiles: torch.Tensor,
    y_mean: torch.Tensor,
    y: torch.Tensor,
    q_tensor: torch.Tensor,
) -> torch.Tensor:
    diff = y.unsqueeze(-1) - quantiles
    pinball = torch.maximum(q_tensor.unsqueeze(0) * diff, (q_tensor.unsqueeze(0) - 1.0) * diff).mean()
    loss_pt = 0.70 * F.mse_loss(y_mean, y) + 0.30 * F.smooth_l1_loss(y_mean, y, beta=0.5)
    return 0.55 * pinball + 0.45 * loss_pt


def _to_tensors(
    feats: dict[str, Any],
    h: np.ndarray | None,
    device: torch.device | str,
) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(feats["x_ple"]).to(device),
        torch.from_numpy(feats["x_rg"]).to(device),
        torch.from_numpy(feats["x_rz"]).to(device),
        torch.from_numpy(feats["x_cat"]).to(device),
        torch.from_numpy(h).to(device) if h is not None else None,
    )


def _train_single_tabr_fold(
    feats_tr: dict[str, Any],
    y_tr: np.ndarray,
    feats_va: dict[str, Any],
    y_va: np.ndarray,
    h_tr: np.ndarray | None,
    h_va: np.ndarray | None,
    cat_cardinalities: list[int],
    *,
    task: str,
    n_classes: int,
    d_main: int = 192,
    top_k: int = 32,
    dropout: float = 0.20,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-3,
    epochs: int = 90,
    patience: int = 16,
    batch_size: int = 64,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[TabRNet, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    llm_dim = 0 if h_tr is None else h_tr.shape[1]
    model = TabRNet(
        ple_dim=feats_tr["x_ple"].shape[1],
        n_rg=feats_tr["x_rg"].shape[1],
        n_rz=feats_tr["x_rz"].shape[1],
        cat_cardinalities=cat_cardinalities,
        task=task,
        n_classes=n_classes,
        llm_dim=llm_dim,
        d_main=d_main,
        top_k=top_k,
        dropout=dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    q_tensor = torch.tensor(QUANTILES_9, dtype=torch.float32, device=device)

    tr_t = _to_tensors(feats_tr, h_tr, device)
    va_t = _to_tensors(feats_va, h_va, device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    va_y_cls = torch.from_numpy(y_va).long().to(device) if task == "classification" else None
    va_y_reg = torch.from_numpy(y_va).float().to(device) if task != "classification" else None
    n = len(y_tr)

    best_loss = float("inf")
    top_states: list[tuple[float, dict[str, torch.Tensor]]] = []
    no_imp = 0

    for _ in range(epochs):
        model.train()
        # Cache context encodings once per epoch (TabR fast context refresh)
        with torch.no_grad():
            ctx_enc = model.encode(*tr_t)
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx_t = perm[i : i + batch_size]
            if len(idx_t) < 2:
                continue
            q_enc = model.encode(
                tr_t[0][idx_t],
                tr_t[1][idx_t],
                tr_t[2][idx_t],
                tr_t[3][idx_t],
                tr_t[4][idx_t] if tr_t[4] is not None else None,
            )
            out = model.forward_with_context(q_enc, ctx_enc, y_tr_t, exclude_self_idx=idx_t)
            if task == "classification":
                loss = F.cross_entropy(out["logits"], y_tr_t[idx_t].long(), label_smoothing=0.05)
            else:
                loss = _tabr_reg_loss(out["quantiles"], out["y_mean"], y_tr_t[idx_t].float(), q_tensor)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            c_enc = model.encode(*tr_t)
            q_enc = model.encode(*va_t)
            va_out = model.forward_with_context(q_enc, c_enc, y_tr_t)
            if task == "classification":
                assert va_y_cls is not None
                va_loss = float(F.cross_entropy(va_out["logits"], va_y_cls).item())
            else:
                assert va_y_reg is not None
                va_loss = float(torch.sqrt(F.mse_loss(va_out["y_mean"], va_y_reg)).item())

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


def fit_tabr_ensemble(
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
    d_main: int = 192,
    top_k: int = 32,
    dropout: float = 0.20,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Train a K-fold TabR ensemble strictly on ``df_train`` and return OOF (+ optional eval) predictions."""
    prep = PLETabularPreprocessor(num_cols, cat_cols, n_bins=n_bins).fit(df_train)
    f_tr_all = prep.transform(df_train)
    f_ev_all = prep.transform(df_eval) if df_eval is not None else None

    cat_enc: CategoricalTEOHEEncoder | None = None
    if cat_cols:
        cat_enc = CategoricalTEOHEEncoder(cat_cols, task=task, n_classes=n_classes)
        te_tr = cat_enc.fit_transform(df_train, y_train, seed=seed)
        if te_tr.shape[1] > 0:
            f_tr_all["x_rz"] = (
                np.hstack([f_tr_all["x_rz"], te_tr]).astype(np.float32)
                if f_tr_all["x_rz"].shape[1] > 0
                else te_tr
            )
            if f_ev_all is not None and df_eval is not None:
                te_ev = cat_enc.transform(df_eval)
                f_ev_all["x_rz"] = (
                    np.hstack([f_ev_all["x_rz"], te_ev]).astype(np.float32)
                    if f_ev_all["x_rz"].shape[1] > 0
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

    models: list[TabRNet] = []
    fold_losses: list[float] = []
    fold_ctx_idx: list[np.ndarray] = []
    ev_probs_list: list[np.ndarray] = []
    ev_q_list: list[np.ndarray] = []
    ev_m_list: list[np.ndarray] = []

    oof_probs = np.zeros((len(df_train), n_classes), dtype=np.float32) if task == "classification" else None
    oof_ym = np.zeros((len(df_train),), dtype=np.float32) if task == "regression" else None
    oof_q = np.zeros((len(df_train), 9), dtype=np.float32) if task == "regression" else None

    ev_t = _to_tensors(f_ev_all, h_ev_p, device) if f_ev_all is not None else None

    for fi, (ti, vi) in enumerate(splits):
        f_tr = {k: v[ti] for k, v in f_tr_all.items() if k != "ple_list"}
        f_va = {k: v[vi] for k, v in f_tr_all.items() if k != "ple_list"}
        ht = h_tr_p[ti] if h_tr_p is not None else None
        hv = h_tr_p[vi] if h_tr_p is not None else None
        m, vl = _train_single_tabr_fold(
            f_tr,
            y_train[ti],
            f_va,
            y_train[vi],
            ht,
            hv,
            prep.cat_cardinalities_,
            task=task,
            n_classes=n_classes,
            d_main=d_main,
            top_k=top_k,
            dropout=dropout,
            seed=seed + fi * 23,
            device=device,
        )
        models.append(m)
        fold_losses.append(vl)
        fold_ctx_idx.append(ti)

        tr_t = _to_tensors(f_tr, ht, device)
        va_t = _to_tensors(f_va, hv, device)
        y_ti_t = torch.from_numpy(y_train[ti]).to(device)
        with torch.no_grad():
            c_enc = m.encode(*tr_t)
            va_out = m.forward_with_context(m.encode(*va_t), c_enc, y_ti_t)
            ev_out = m.forward_with_context(m.encode(*ev_t), c_enc, y_ti_t) if ev_t is not None else None
            if task == "classification":
                assert oof_probs is not None
                oof_probs[vi] = F.softmax(va_out["logits"], dim=-1).cpu().numpy().astype(np.float32)
                if ev_out is not None:
                    ev_probs_list.append(F.softmax(ev_out["logits"], dim=-1).cpu().numpy().astype(np.float32))
            else:
                assert oof_ym is not None and oof_q is not None
                oof_ym[vi] = va_out["y_mean"].cpu().numpy().astype(np.float32)
                oof_q[vi] = va_out["quantiles"].cpu().numpy().astype(np.float32)
                if ev_out is not None:
                    ev_q_list.append(ev_out["quantiles"].cpu().numpy().astype(np.float32))
                    ev_m_list.append(ev_out["y_mean"].cpu().numpy().astype(np.float32))

    eval_pred: dict[str, np.ndarray] | None = None
    if task == "classification":
        if ev_probs_list:
            ev_probs = np.mean(ev_probs_list, axis=0).astype(np.float32)
            eval_pred = {"probs": ev_probs, "logits": np.log(np.clip(ev_probs, 1e-12, 1.0)).astype(np.float32)}
        assert oof_probs is not None
        oof_pred = {"probs": oof_probs, "logits": np.log(np.clip(oof_probs, 1e-12, 1.0)).astype(np.float32)}
    else:
        if ev_m_list:
            eval_pred = {
                "quantiles": np.mean(ev_q_list, axis=0).astype(np.float32),
                "y_mean": np.mean(ev_m_list, axis=0).astype(np.float32),
            }
        assert oof_ym is not None and oof_q is not None
        oof_pred = {"y_mean": oof_ym, "quantiles": oof_q}

    return {
        "prep": prep,
        "cat_enc": cat_enc,
        "scaler_h": scaler_h,
        "pca_h": pca_h,
        "models": models,
        "fold_losses": fold_losses,
        "fold_ctx_idx": fold_ctx_idx,
        "tr_feats": {k: v for k, v in f_tr_all.items() if k != "ple_list"},
        "tr_h": h_tr_p,
        "y_train": y_train,
        "eval_pred": eval_pred,
        "oof_pred": oof_pred,
        "config": {
            "task": task,
            "n_classes": n_classes,
            "d_main": d_main,
            "top_k": top_k,
            "dropout": dropout,
            "llm_dim": 0 if h_tr_p is None else int(h_tr_p.shape[1]),
            "n_rz": int(f_tr_all["x_rz"].shape[1]),
        },
    }


@torch.no_grad()
def predict_tabr_ensemble(
    ens: dict[str, Any],
    df: pd.DataFrame,
    h_llm: np.ndarray | None = None,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run retrieval-augmented inference with a fitted TabR ensemble on ``df``."""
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

    q_t = _to_tensors(feats, h_p, device)
    c_feats = ens["tr_feats"]
    c_h = ens["tr_h"]
    y_tr = ens["y_train"]
    task = ens["config"]["task"]

    probs_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    m_list: list[np.ndarray] = []

    for m, ti in zip(ens["models"], ens["fold_ctx_idx"]):
        m.eval()
        f_ti = {k: v[ti] for k, v in c_feats.items()}
        h_ti = c_h[ti] if c_h is not None else None
        c_t = _to_tensors(f_ti, h_ti, device)
        c_enc = m.encode(*c_t)
        q_enc = m.encode(*q_t)
        out = m.forward_with_context(q_enc, c_enc, torch.from_numpy(y_tr[ti]).to(device))
        if task == "classification":
            probs_list.append(F.softmax(out["logits"], dim=-1).cpu().numpy().astype(np.float32))
        else:
            q_list.append(out["quantiles"].cpu().numpy().astype(np.float32))
            m_list.append(out["y_mean"].cpu().numpy().astype(np.float32))

    if task == "classification":
        probs = np.mean(probs_list, axis=0).astype(np.float32)
        return {"probs": probs, "logits": np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float32)}
    return {
        "quantiles": np.mean(q_list, axis=0).astype(np.float32),
        "y_mean": np.mean(m_list, axis=0).astype(np.float32),
    }


def serialize_tabr_ensemble(ens: dict[str, Any]) -> dict[str, Any]:
    """Serialize a fitted TabR ensemble to a CPU-safe state dictionary."""
    return {
        "prep": ens["prep"].to_state_dict(),
        "cat_enc": ens.get("cat_enc"),
        "scaler_h": ens["scaler_h"],
        "pca_h": ens["pca_h"],
        "config": ens["config"],
        "models_state": [{k: v.cpu() for k, v in m.state_dict().items()} for m in ens["models"]],
        "fold_losses": ens["fold_losses"],
        "fold_ctx_idx": ens["fold_ctx_idx"],
        "tr_feats": ens["tr_feats"],
        "tr_h": ens["tr_h"],
        "y_train": ens["y_train"],
    }


def deserialize_tabr_ensemble(d: dict[str, Any], device: torch.device | str = "cpu") -> dict[str, Any]:
    """Restore a serialized TabR ensemble onto ``device``."""
    prep = PLETabularPreprocessor.from_state_dict(d["prep"])
    cfg = d["config"]
    models: list[TabRNet] = []
    n_rg = len(prep.num_cols)
    n_rz = int(cfg.get("n_rz", len(prep.num_cols) * 3 + len(prep.cat_cols)))
    for st in d["models_state"]:
        m = TabRNet(
            ple_dim=prep.ple_dim_,
            n_rg=n_rg,
            n_rz=n_rz,
            cat_cardinalities=prep.cat_cardinalities_,
            task=cfg["task"],
            n_classes=cfg["n_classes"],
            llm_dim=cfg["llm_dim"],
            d_main=cfg["d_main"],
            top_k=cfg["top_k"],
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
        "fold_ctx_idx": d["fold_ctx_idx"],
        "tr_feats": d["tr_feats"],
        "tr_h": d["tr_h"],
        "y_train": d["y_train"],
    }
