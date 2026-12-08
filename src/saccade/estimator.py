"""Scikit-learn-style public estimators for Saccade.

This module provides :class:`SaccadeClassifier` and :class:`SaccadeRegressor`,
the primary user-facing entry points for training, calibrating, saving, and
running Saccade ensembles on tabular and multimodal (tabular + free-text) data.
"""

from __future__ import annotations

import copy
import inspect
import random
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold

from saccade.auto import AutoPlan, PresetType, resolve_auto_plan
from saccade.calibration import (
    calibrate_classification_blend,
    calibrate_regression_blend,
)
from saccade.hardware import HardwareProfile, detect_hardware_profile
from saccade.metrics import softmax_temperature
from saccade.models.backbone import (
    DEFAULT_LLM_MODEL,
    LLMDecisionBackbone,
    RowTextCodec,
    extract_llm_features,
    predict_llm_decision_backbone,
    train_llm_decision_backbone,
)
from saccade.models.kernels import (
    KernelPLEClassifier,
    KernelPLEHead,
    MixedMultiScaleARDGP,
    MultiScaleARDGP,
    MultiScaleARDGPClassifier,
    RidgePLEClassifier,
    RidgePLEHead,
)
from saccade.models.realmlp import (
    deserialize_realmlp_ensemble,
    fit_realmlp_ensemble,
    predict_realmlp_ensemble,
    serialize_realmlp_ensemble,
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
from saccade.preprocessing import (
    NumericInteractionTransformer,
    PLETabularPreprocessor,
    TargetNormalizer,
    ensure_dataframe,
    infer_column_types,
)
from saccade.quantiles import (
    QUANTILES_5,
    QUANTILES_5_IDX,
    QUANTILES_9,
    apply_cqr_deltas,
    apply_split_conformal_radii,
    fit_cqr_deltas,
    fit_split_conformal_radii,
)

ModeType = Literal["auto", "tabular_only", "frozen", "lora_text"]
TargetTransformType = Literal["auto", "none", "log1p"]
ConformalMethodType = Literal["cqr", "split", "none"]
DeviceType = Literal["auto", "cpu", "cuda"]


class SaccadeHintWarning(UserWarning):
    """Non-fatal advisory warning emitted by Saccade for modeling recommendations."""


def _maybe_warn_frozen_text(
    resolved_mode: str,
    text_cols: list[str],
    device: str,
) -> None:
    """Emit a single advisory warning when running ``mode='frozen'`` on free-text columns."""
    if resolved_mode != "frozen" or not text_cols:
        return
    if device.startswith("cuda"):
        msg = (
            f"Running in mode='frozen' with free-text columns ({text_cols}). "
            "Frozen LLM embeddings are fast, but mode='lora_text' typically yields "
            "significantly higher accuracy/R2 on text-rich datasets."
        )
    else:
        msg = (
            f"Detected free-text columns ({text_cols}) on CPU; using mode='frozen'. "
            "For higher quality on text-rich datasets, run on a CUDA GPU with mode='lora_text'."
        )
    warnings.warn(msg, SaccadeHintWarning, stacklevel=3)


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible fits."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_mode(
    mode: ModeType,
    text_cols: list[str],
    device: str,
) -> Literal["tabular_only", "frozen", "lora_text"]:
    """Resolve ``mode="auto"`` based on whether free-text columns are present."""
    if mode == "auto":
        if not text_cols:
            return "tabular_only"
        return "lora_text" if device.startswith("cuda") else "frozen"
    return mode


class _BaseSaccadeEstimator:
    """Shared hyperparameter, hardware, and serialization mixin for Saccade estimators."""

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return estimator hyperparameters as a dictionary (scikit-learn compatible)."""
        sig = inspect.signature(self.__init__)
        return {
            name: getattr(self, name)
            for name in sig.parameters
            if name != "self"
        }

    def set_params(self, **params: Any) -> _BaseSaccadeEstimator:
        """Set estimator hyperparameters in-place and return ``self``."""
        valid = set(self.get_params(deep=False).keys())
        for key, value in params.items():
            if key not in valid:
                raise ValueError(
                    f"Invalid parameter {key!r} for {self.__class__.__name__}. "
                    f"Valid parameters: {sorted(valid)}"
                )
            setattr(self, key, value)
        return self

    def _resolve_hardware(self, device: DeviceType) -> tuple[HardwareProfile, str]:
        """Detect hardware profile and resolve target device."""
        profile = detect_hardware_profile(device=device)
        return profile, profile.device

    def _check_is_fitted(self) -> None:
        if not getattr(self, "_is_fitted", False):
            raise RuntimeError(
                f"{self.__class__.__name__} instance is not fitted yet. "
                "Call 'fit' before using this estimator."
            )

    def save(self, path: str | Path) -> Path:
        """Persist the fitted tabular estimator (experts, preprocessors, and calibration) via ``torch.save``.

        Note: For multimodal runs (``mode="frozen"`` / ``mode="lora_text"``), LLM backbone
        weights are not bundled inside the ``.pt`` checkpoint.
        """
        self._check_is_fitted()
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = self._serialize_state()
        torch.save(payload, dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> Any:
        """Load a previously saved Saccade estimator from disk."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("estimator_class") != cls.__name__:
            raise ValueError(
                f"Checkpoint was saved by {payload.get('estimator_class')!r}, "
                f"not {cls.__name__!r}."
            )
        instance = cls(**payload["params"])
        instance._deserialize_state(payload)
        return instance

    def _serialize_state(self) -> dict[str, Any]:
        raise NotImplementedError

    def _deserialize_state(self, payload: dict[str, Any]) -> None:
        raise NotImplementedError


class SaccadeClassifier(_BaseSaccadeEstimator):
    """Pure-neural tabular and multimodal classifier with 100%-data OOF calibration.

    ``SaccadeClassifier`` automatically adapts its architecture and micro-portfolio
    to the dataset via ``preset`` (``"fast"``, ``"balanced"``, or ``"best"``),
    trains all enabled experts across shared K-fold splits over 100% of ``X``,
    and calibrates simplex blend weights and post-hoc temperature scaling on
    leak-free out-of-fold predictions.
    """

    def __init__(
        self,
        *,
        mode: ModeType = "auto",
        preset: PresetType = "balanced",
        n_folds: int | None = None,
        enable_tabm: bool = True,
        enable_tabr: bool = True,
        enable_realmlp: bool = True,
        enable_gp: bool = True,
        enable_ridge_ple: bool = True,
        enable_kernel_ple: bool = True,
        tabm_k: int | None = None,
        tabm_d_block: int | None = None,
        tabm_n_blocks: int | None = None,
        tabm_dropout: float | None = None,
        tabr_d_main: int | None = None,
        tabr_k_neighbors: int | None = None,
        tabr_dropout: float | None = None,
        ple_n_bins: int | None = None,
        enable_interactions: bool | Literal["auto"] = "auto",
        max_interactions: int = 16,
        gp_max_rows: int = 4000,
        backbone_model: str = DEFAULT_LLM_MODEL,
        backbone_adapter: str | None = None,
        llm_loops: int = 2,
        llm_lora_r: int = 32,
        llm_lora_alpha: int = 64,
        llm_epochs: int = 4,
        llm_lr: float = 6e-5,
        llm_max_tokens: int = 512,
        llm_fp8: bool = False,
        device: DeviceType = "auto",
        random_state: int = 42,
    ) -> None:
        self.mode = mode
        self.preset = preset
        self.n_folds = n_folds
        self.enable_tabm = enable_tabm
        self.enable_tabr = enable_tabr
        self.enable_realmlp = enable_realmlp
        self.enable_gp = enable_gp
        self.enable_ridge_ple = enable_ridge_ple
        self.enable_kernel_ple = enable_kernel_ple
        self.tabm_k = tabm_k
        self.tabm_d_block = tabm_d_block
        self.tabm_n_blocks = tabm_n_blocks
        self.tabm_dropout = tabm_dropout
        self.tabr_d_main = tabr_d_main
        self.tabr_k_neighbors = tabr_k_neighbors
        self.tabr_dropout = tabr_dropout
        self.ple_n_bins = ple_n_bins
        self.enable_interactions = enable_interactions
        self.max_interactions = max_interactions
        self.gp_max_rows = gp_max_rows
        self.backbone_model = backbone_model
        self.backbone_adapter = backbone_adapter
        self.llm_loops = llm_loops
        self.llm_lora_r = llm_lora_r
        self.llm_lora_alpha = llm_lora_alpha
        self.llm_epochs = llm_epochs
        self.llm_lr = llm_lr
        self.llm_max_tokens = llm_max_tokens
        self.llm_fp8 = llm_fp8
        self.device = device
        self.random_state = random_state

        self._is_fitted = False
        self._llm_backbone: LLMDecisionBackbone | None = None
        self._llm_codec: RowTextCodec | None = None
        self._llm_pool: Any = None
        self._llm_head: Any = None
        self._llm_ple: PLETabularPreprocessor | None = None

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: np.ndarray | pd.Series | list[Any],
        *,
        num_cols: list[str] | None = None,
        cat_cols: list[str] | None = None,
        text_cols: list[str] | None = None,
    ) -> SaccadeClassifier:
        """Fit the Saccade classification ensemble using 100%-data K-fold OOF calibration."""
        _seed_everything(self.random_state)
        df = ensure_dataframe(X).reset_index(drop=True)
        y_arr = np.asarray(y)
        classes, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = int(len(classes))
        if n_classes < 2:
            raise ValueError(f"SaccadeClassifier requires at least 2 classes, got {n_classes}.")

        inferred_num, inferred_cat, inferred_text = infer_column_types(
            df, numeric_cols=num_cols, categorical_cols=cat_cols, text_cols=text_cols
        )
        profile, resolved_device = self._resolve_hardware(self.device)
        resolved_mode = _resolve_mode(self.mode, inferred_text, resolved_device)

        plan: AutoPlan = resolve_auto_plan(
            len(df),
            len(inferred_num),
            len(inferred_cat),
            len(inferred_text),
            n_classes=n_classes,
            task="classification",
            preset=self.preset,
            gp_max_rows=self.gp_max_rows,
            n_folds=self.n_folds,
            tabm_k=self.tabm_k,
            tabm_d_block=self.tabm_d_block,
            tabm_n_blocks=self.tabm_n_blocks,
            tabm_dropout=self.tabm_dropout,
            tabr_d_main=self.tabr_d_main,
            tabr_k_neighbors=self.tabr_k_neighbors,
            tabr_dropout=self.tabr_dropout,
            ple_n_bins=self.ple_n_bins,
            enable_interactions=self.enable_interactions,
        )

        self.classes_ = classes
        self.n_classes_ = n_classes
        self.num_cols_ = list(inferred_num)
        self.cat_cols_ = list(inferred_cat)
        self.text_cols_ = list(inferred_text)
        self.resolved_mode_ = resolved_mode
        self.hardware_profile_ = profile
        self.auto_plan_ = plan
        self._resolved_device = resolved_device
        self.feature_names_in_ = list(df.columns)

        min_cls = int(np.bincount(y_idx).min())
        eff_folds = max(2, min(plan.n_folds, min_cls))
        skf = StratifiedKFold(n_splits=eff_folds, shuffle=True, random_state=self.random_state)
        splits = list(skf.split(df, y_idx))

        self._inter: NumericInteractionTransformer | None = None
        df_inter = df
        inter_num_cols = list(self.num_cols_)
        if plan.enable_interactions and len(self.num_cols_) >= 2:
            self._inter = NumericInteractionTransformer(
                self.num_cols_, max_extra=self.max_interactions
            ).fit(df, y_idx.astype(np.float64))
            df_inter = self._inter.transform(df)
            inter_num_cols = [c for c in df_inter.columns if c not in self.cat_cols_ and c not in self.text_cols_]
        self._inter_num_cols = inter_num_cols

        h_all: np.ndarray | None = None
        oof_logits: dict[str, np.ndarray] = {}
        self._experts: dict[str, Any] = {}
        self._expert_kinds: dict[str, str] = {}
        self._expert_uses_inter: dict[str, bool] = {}

        if resolved_mode in ("frozen", "lora_text"):
            _maybe_warn_frozen_text(resolved_mode, self.text_cols_, resolved_device)
            use_lora = resolved_mode == "lora_text"
            backbone, tokenizer = LLMDecisionBackbone.from_pretrained(
                self.backbone_model,
                adapter_path=self.backbone_adapter,
                use_lora=use_lora,
                lora_r=self.llm_lora_r,
                lora_alpha=self.llm_lora_alpha,
                fp8=self.llm_fp8 and not use_lora,
                device=resolved_device,
            )
            codec = RowTextCodec(tokenizer, max_tokens=self.llm_max_tokens)
            all_items = codec.encode_dataframe(df, self.num_cols_, self.cat_cols_, self.text_cols_)
            self._llm_backbone = backbone
            self._llm_codec = codec

            if resolved_mode == "frozen":
                h_all = extract_llm_features(
                    backbone, codec, all_items, k_ut=self.llm_loops, device=resolved_device
                )
            else:
                ti0, vi0 = splits[0]
                ple_llm = PLETabularPreprocessor(self.num_cols_, self.cat_cols_, n_bins=plan.ple_n_bins).fit(df.iloc[ti0])
                f_all = ple_llm.transform(df)
                tr_items = [all_items[int(i)] for i in ti0]
                ev_items = [all_items[int(i)] for i in vi0]
                pool, head, llm_ev = train_llm_decision_backbone(
                    backbone,
                    codec,
                    tr_items,
                    ev_items,
                    f_all["x_ple"][ti0],
                    f_all["x_cat"][ti0],
                    f_all["x_ple"][vi0],
                    f_all["x_cat"][vi0],
                    y_idx[ti0],
                    y_idx[vi0],
                    ple_llm.cat_cardinalities_,
                    task="classification",
                    n_classes=n_classes,
                    k_ut=self.llm_loops,
                    epochs=self.llm_epochs,
                    lr=self.llm_lr,
                    device=resolved_device,
                    seed=self.random_state,
                )
                self._llm_ple = ple_llm
                self._llm_pool = pool
                self._llm_head = head
                full_llm = predict_llm_decision_backbone(
                    backbone,
                    codec,
                    pool,
                    head,
                    all_items,
                    f_all["x_ple"],
                    f_all["x_cat"],
                    k_ut=self.llm_loops,
                    task="classification",
                    device=resolved_device,
                )["logits"]
                full_llm[vi0] = llm_ev["logits"]
                oof_logits["llm_lora"] = full_llm
                self._expert_kinds["llm_lora"] = "llm_lora"
                self._expert_uses_inter["llm_lora"] = False

        if self.enable_tabm and (self.num_cols_ or self.cat_cols_ or h_all is not None):
            for spec in plan.tabm_specs:
                use_int = bool(spec["use_interactions"] and self._inter is not None)
                df_in = df_inter if use_int else df
                n_cols = inter_num_cols if use_int else self.num_cols_
                ens = fit_tabm_ensemble(
                    df_in,
                    y_idx,
                    None,
                    n_cols,
                    self.cat_cols_,
                    task="classification",
                    n_classes=n_classes,
                    h_train=h_all,
                    n_folds=eff_folds,
                    n_bins=plan.ple_n_bins,
                    splits=splits,
                    d_model=spec["d_model"],
                    n_blocks=spec["n_blocks"],
                    k=spec["k"],
                    dropout=spec["dropout"],
                    seed=self.random_state + int(spec["seed_offset"]),
                    device=resolved_device,
                )
                name = str(spec["name"])
                self._experts[name] = serialize_tabm_ensemble(ens)
                self._expert_kinds[name] = "tabm"
                self._expert_uses_inter[name] = use_int
                oof_logits[name] = ens["oof_pred"]["logits"]

        if self.enable_tabr and (self.num_cols_ or self.cat_cols_ or h_all is not None):
            for spec in plan.tabr_specs:
                use_int = bool(spec["use_interactions"] and self._inter is not None)
                df_in = df_inter if use_int else df
                n_cols = inter_num_cols if use_int else self.num_cols_
                ens = fit_tabr_ensemble(
                    df_in,
                    y_idx,
                    None,
                    n_cols,
                    self.cat_cols_,
                    task="classification",
                    n_classes=n_classes,
                    h_train=h_all,
                    n_folds=eff_folds,
                    n_bins=plan.ple_n_bins,
                    splits=splits,
                    d_main=spec["d_main"],
                    top_k=spec["top_k"],
                    dropout=spec["dropout"],
                    seed=self.random_state + int(spec["seed_offset"]),
                    device=resolved_device,
                )
                name = str(spec["name"])
                self._experts[name] = serialize_tabr_ensemble(ens)
                self._expert_kinds[name] = "tabr"
                self._expert_uses_inter[name] = use_int
                oof_logits[name] = ens["oof_pred"]["logits"]

        if self.enable_realmlp and (self.num_cols_ or self.cat_cols_):
            rmlp_variants = [("realmlp", "silu", plan.tabm_dropout, 53)]
            if self.preset in ("balanced", "best"):
                rmlp_variants.append(("realmlp_mish", "mish", min(0.35, plan.tabm_dropout + 0.08), 89))
            for rname, ract, rdrop, rseed in rmlp_variants:
                rmlp_ens = fit_realmlp_ensemble(
                    df_inter if self._inter is not None else df,
                    y_idx,
                    inter_num_cols if self._inter is not None else self.num_cols_,
                    self.cat_cols_,
                    task="classification",
                    n_classes=n_classes,
                    n_folds=eff_folds,
                    n_bins=plan.ple_n_bins,
                    splits=splits,
                    hidden_dim=plan.tabm_d_block,
                    n_layers=max(2, plan.tabm_n_blocks),
                    dropout=rdrop,
                    activation=ract,
                    seed=self.random_state + rseed,
                    device=resolved_device,
                )
                self._experts[rname] = serialize_realmlp_ensemble(rmlp_ens)
                self._expert_kinds[rname] = "realmlp"
                self._expert_uses_inter[rname] = self._inter is not None
                oof_logits[rname] = rmlp_ens["oof_pred"]["logits"]

        if self.enable_gp and plan.use_gp_experts and (self.num_cols_ or self.cat_cols_):
            ard_models: list[MultiScaleARDGPClassifier] = []
            oof_ard = np.zeros((len(df), n_classes), dtype=np.float32)
            for fi, (ti, vi) in enumerate(splits):
                m_ard, _ = MultiScaleARDGPClassifier(
                    self.num_cols_, self.cat_cols_, max_points=min(1000, self.gp_max_rows)
                ).fit_with_loo(
                    df.iloc[ti].reset_index(drop=True),
                    y_idx[ti],
                    steps=45 if fi == 0 else 25,
                    device=resolved_device,
                    seed=self.random_state + fi,
                )
                ard_models.append(m_ard)
                oof_ard[vi] = m_ard.predict(df.iloc[vi].reset_index(drop=True), device=resolved_device)["logits"]
            self._experts["ard_gp"] = ard_models
            self._expert_kinds["ard_gp"] = "kfold_gp_cls"
            self._expert_uses_inter["ard_gp"] = False
            oof_logits["ard_gp"] = oof_ard

        if self.enable_ridge_ple and (self.num_cols_ or self.cat_cols_):
            ridge_models: list[RidgePLEClassifier] = []
            oof_r = np.zeros((len(df), n_classes), dtype=np.float32)
            for fi, (ti, vi) in enumerate(splits):
                m = RidgePLEClassifier(self.num_cols_, self.cat_cols_, n_bins=plan.ple_n_bins).fit(
                    df.iloc[ti].reset_index(drop=True), y_idx[ti], seed=self.random_state + fi
                )
                ridge_models.append(m)
                oof_r[vi] = m.predict(df.iloc[vi].reset_index(drop=True))["logits"]
            self._experts["ridge_ple"] = ridge_models
            self._expert_kinds["ridge_ple"] = "kfold_cls"
            self._expert_uses_inter["ridge_ple"] = False
            oof_logits["ridge_ple"] = oof_r

        if self.enable_kernel_ple and plan.use_gp_experts and (self.num_cols_ or self.cat_cols_):
            kple_models: list[KernelPLEClassifier] = []
            oof_k = np.zeros((len(df), n_classes), dtype=np.float32)
            for fi, (ti, vi) in enumerate(splits):
                m = KernelPLEClassifier(
                    self.num_cols_, self.cat_cols_, n_bins=plan.ple_n_bins, max_points=self.gp_max_rows
                ).fit(df.iloc[ti].reset_index(drop=True), y_idx[ti], seed=self.random_state + fi)
                kple_models.append(m)
                oof_k[vi] = m.predict(df.iloc[vi].reset_index(drop=True))["logits"]
            self._experts["kernel_ple"] = kple_models
            self._expert_kinds["kernel_ple"] = "kfold_cls"
            self._expert_uses_inter["kernel_ple"] = False
            oof_logits["kernel_ple"] = oof_k

        if not oof_logits:
            raise ValueError("At least one expert must be enabled.")

        self.expert_names_ = sorted(oof_logits.keys())
        weights, temp = calibrate_classification_blend(
            [oof_logits[name] for name in self.expert_names_],
            y_idx,
        )
        self.blend_weights_ = dict(zip(self.expert_names_, [float(w) for w in weights]))
        self.temperature_ = float(temp)
        self._is_fitted = True
        return self

    def _predict_logits(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        df_orig = ensure_dataframe(X)
        df_inter = self._inter.transform(df_orig) if self._inter is not None else df_orig

        h_llm: np.ndarray | None = None
        items: list[dict[str, Any]] | None = None
        if self.resolved_mode_ in ("frozen", "lora_text") and self._llm_backbone is not None and self._llm_codec is not None:
            items = self._llm_codec.encode_dataframe(df_orig, self.num_cols_, self.cat_cols_, self.text_cols_)
            if self.resolved_mode_ == "frozen":
                h_llm = extract_llm_features(
                    self._llm_backbone, self._llm_codec, items, k_ut=self.llm_loops, device=self._resolved_device
                )

        blended = np.zeros((len(df_orig), self.n_classes_), dtype=np.float64)
        for name in self.expert_names_:
            w = self.blend_weights_[name]
            if w <= 0.0:
                continue
            kind = self._expert_kinds[name]
            df_in = df_inter if self._expert_uses_inter.get(name, False) else df_orig
            if kind == "tabm":
                ens = deserialize_tabm_ensemble(self._experts[name], device=self._resolved_device)
                logits = predict_tabm_ensemble(ens, df_in, h_llm=h_llm, device=self._resolved_device)["logits"]
            elif kind == "tabr":
                ens = deserialize_tabr_ensemble(self._experts[name], device=self._resolved_device)
                logits = predict_tabr_ensemble(ens, df_in, h_llm=h_llm, device=self._resolved_device)["logits"]
            elif kind == "realmlp":
                ens = deserialize_realmlp_ensemble(self._experts[name], device=self._resolved_device)
                logits = predict_realmlp_ensemble(ens, df_in, device=self._resolved_device)["logits"]
            elif kind == "kfold_gp_cls":
                probs = np.mean(
                    [m.predict(df_in, device=self._resolved_device)["probs"] for m in self._experts[name]],
                    axis=0,
                )
                logits = np.log(np.clip(probs, 1e-12, 1.0))
            elif kind == "kfold_cls":
                probs = np.mean([m.predict(df_in)["probs"] for m in self._experts[name]], axis=0)
                logits = np.log(np.clip(probs, 1e-12, 1.0))
            elif kind == "llm_lora" and items is not None and self._llm_ple is not None:
                feats = self._llm_ple.transform(df_orig)
                logits = predict_llm_decision_backbone(
                    self._llm_backbone,  # type: ignore[arg-type]
                    self._llm_codec,  # type: ignore[arg-type]
                    self._llm_pool,
                    self._llm_head,
                    items,
                    feats["x_ple"],
                    feats["x_cat"],
                    k_ut=self.llm_loops,
                    task="classification",
                    device=self._resolved_device,
                )["logits"]
            else:
                continue
            blended += w * logits
        return blended

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict calibrated class probabilities for ``X``."""
        return softmax_temperature(self._predict_logits(X), self.temperature_)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict class labels for ``X``."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: pd.DataFrame | np.ndarray, y: np.ndarray | pd.Series | list[Any]) -> float:
        """Return classification accuracy on ``(X, y)``."""
        return float(accuracy_score(np.asarray(y), self.predict(X)))

    def _serialize_state(self) -> dict[str, Any]:
        return {
            "estimator_class": self.__class__.__name__,
            "params": self.get_params(),
            "classes_": self.classes_,
            "n_classes_": self.n_classes_,
            "num_cols_": self.num_cols_,
            "cat_cols_": self.cat_cols_,
            "text_cols_": self.text_cols_,
            "_inter_num_cols": self._inter_num_cols,
            "_inter": self._inter,
            "resolved_mode_": self.resolved_mode_,
            "auto_plan_": self.auto_plan_,
            "feature_names_in_": self.feature_names_in_,
            "expert_names_": self.expert_names_,
            "blend_weights_": self.blend_weights_,
            "temperature_": self.temperature_,
            "_experts": copy.deepcopy(self._experts),
            "_expert_kinds": dict(self._expert_kinds),
            "_expert_uses_inter": dict(self._expert_uses_inter),
        }

    def _deserialize_state(self, payload: dict[str, Any]) -> None:
        profile, resolved_device = self._resolve_hardware(self.device)
        self.hardware_profile_ = profile
        self._resolved_device = resolved_device
        self.classes_ = payload["classes_"]
        self.n_classes_ = payload["n_classes_"]
        self.num_cols_ = payload["num_cols_"]
        self.cat_cols_ = payload["cat_cols_"]
        self.text_cols_ = payload["text_cols_"]
        self._inter_num_cols = payload["_inter_num_cols"]
        self._inter = payload["_inter"]
        self.resolved_mode_ = payload["resolved_mode_"]
        self.auto_plan_ = payload["auto_plan_"]
        self.feature_names_in_ = payload["feature_names_in_"]
        self.expert_names_ = payload["expert_names_"]
        self.blend_weights_ = payload["blend_weights_"]
        self.temperature_ = payload["temperature_"]
        self._experts = payload["_experts"]
        self._expert_kinds = payload["_expert_kinds"]
        self._expert_uses_inter = payload["_expert_uses_inter"]
        self._is_fitted = True


class SaccadeRegressor(_BaseSaccadeEstimator):
    """Pure-neural tabular and multimodal regressor with 100%-data OOF calibration & CQR.

    ``SaccadeRegressor`` automatically adapts its architecture and micro-portfolio
    to the dataset via ``preset`` (``"fast"``, ``"balanced"``, or ``"best"``),
    trains all enabled experts across shared K-fold splits over 100% of ``X``,
    and calibrates simplex blend weights and Conformalized Quantile Regression
    (CQR) intervals on leak-free out-of-fold predictions.
    """

    def __init__(
        self,
        *,
        mode: ModeType = "auto",
        preset: PresetType = "balanced",
        n_folds: int | None = None,
        target_transform: TargetTransformType = "auto",
        conformal_method: ConformalMethodType = "cqr",
        enable_tabm: bool = True,
        enable_tabr: bool = True,
        enable_realmlp: bool = True,
        enable_gp: bool = True,
        enable_kernel_ple: bool = True,
        enable_ridge_ple: bool = True,
        tabm_k: int | None = None,
        tabm_d_block: int | None = None,
        tabm_n_blocks: int | None = None,
        tabm_dropout: float | None = None,
        tabr_d_main: int | None = None,
        tabr_k_neighbors: int | None = None,
        tabr_dropout: float | None = None,
        ple_n_bins: int | None = None,
        enable_interactions: bool | Literal["auto"] = "auto",
        max_interactions: int = 16,
        gp_max_rows: int = 4000,
        gp_steps: int | None = None,
        backbone_model: str = DEFAULT_LLM_MODEL,
        backbone_adapter: str | None = None,
        llm_loops: int = 2,
        llm_lora_r: int = 32,
        llm_lora_alpha: int = 64,
        llm_epochs: int = 4,
        llm_lr: float = 6e-5,
        llm_max_tokens: int = 512,
        llm_fp8: bool = False,
        device: DeviceType = "auto",
        random_state: int = 42,
    ) -> None:
        self.mode = mode
        self.preset = preset
        self.n_folds = n_folds
        self.target_transform = target_transform
        self.conformal_method = conformal_method
        self.enable_tabm = enable_tabm
        self.enable_tabr = enable_tabr
        self.enable_realmlp = enable_realmlp
        self.enable_gp = enable_gp
        self.enable_kernel_ple = enable_kernel_ple
        self.enable_ridge_ple = enable_ridge_ple
        self.tabm_k = tabm_k
        self.tabm_d_block = tabm_d_block
        self.tabm_n_blocks = tabm_n_blocks
        self.tabm_dropout = tabm_dropout
        self.tabr_d_main = tabr_d_main
        self.tabr_k_neighbors = tabr_k_neighbors
        self.tabr_dropout = tabr_dropout
        self.ple_n_bins = ple_n_bins
        self.enable_interactions = enable_interactions
        self.max_interactions = max_interactions
        self.gp_max_rows = gp_max_rows
        self.gp_steps = gp_steps
        self.backbone_model = backbone_model
        self.backbone_adapter = backbone_adapter
        self.llm_loops = llm_loops
        self.llm_lora_r = llm_lora_r
        self.llm_lora_alpha = llm_lora_alpha
        self.llm_epochs = llm_epochs
        self.llm_lr = llm_lr
        self.llm_max_tokens = llm_max_tokens
        self.llm_fp8 = llm_fp8
        self.device = device
        self.random_state = random_state

        self._is_fitted = False
        self._llm_backbone: LLMDecisionBackbone | None = None
        self._llm_codec: RowTextCodec | None = None
        self._llm_pool: Any = None
        self._llm_head: Any = None
        self._llm_ple: PLETabularPreprocessor | None = None

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: np.ndarray | pd.Series | list[float],
        *,
        num_cols: list[str] | None = None,
        cat_cols: list[str] | None = None,
        text_cols: list[str] | None = None,
    ) -> SaccadeRegressor:
        """Fit the Saccade regression ensemble using 100%-data K-fold OOF calibration."""
        _seed_everything(self.random_state)
        df = ensure_dataframe(X).reset_index(drop=True)
        y_raw = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(df) != len(y_raw):
            raise ValueError(f"X has {len(df)} rows but y has {len(y_raw)} values.")

        inferred_num, inferred_cat, inferred_text = infer_column_types(
            df, numeric_cols=num_cols, categorical_cols=cat_cols, text_cols=text_cols
        )
        profile, resolved_device = self._resolve_hardware(self.device)
        resolved_mode = _resolve_mode(self.mode, inferred_text, resolved_device)

        plan: AutoPlan = resolve_auto_plan(
            len(df),
            len(inferred_num),
            len(inferred_cat),
            len(inferred_text),
            task="regression",
            preset=self.preset,
            gp_max_rows=self.gp_max_rows,
            n_folds=self.n_folds,
            tabm_k=self.tabm_k,
            tabm_d_block=self.tabm_d_block,
            tabm_n_blocks=self.tabm_n_blocks,
            tabm_dropout=self.tabm_dropout,
            tabr_d_main=self.tabr_d_main,
            tabr_k_neighbors=self.tabr_k_neighbors,
            tabr_dropout=self.tabr_dropout,
            ple_n_bins=self.ple_n_bins,
            gp_steps=self.gp_steps,
            enable_interactions=self.enable_interactions,
        )

        log_opt: str | bool = (
            "auto"
            if self.target_transform == "auto"
            else (self.target_transform == "log1p")
        )
        target_norm = TargetNormalizer.fit(y_raw, log_target=log_opt)
        y_norm = target_norm.transform(y_raw)

        self.num_cols_ = list(inferred_num)
        self.cat_cols_ = list(inferred_cat)
        self.text_cols_ = list(inferred_text)
        self.resolved_mode_ = resolved_mode
        self.hardware_profile_ = profile
        self.auto_plan_ = plan
        self._resolved_device = resolved_device
        self.feature_names_in_ = list(df.columns)
        self.target_normalizer_ = target_norm

        eff_folds = max(2, min(plan.n_folds, len(df) // 4))
        kf = KFold(n_splits=eff_folds, shuffle=True, random_state=self.random_state)
        splits = list(kf.split(df))

        self._inter: NumericInteractionTransformer | None = None
        df_inter = df
        inter_num_cols = list(self.num_cols_)
        if plan.enable_interactions and len(self.num_cols_) >= 2:
            self._inter = NumericInteractionTransformer(
                self.num_cols_, max_extra=self.max_interactions
            ).fit(df, y_norm)
            df_inter = self._inter.transform(df)
            inter_num_cols = [c for c in df_inter.columns if c not in self.cat_cols_ and c not in self.text_cols_]
        self._inter_num_cols = inter_num_cols

        h_all: np.ndarray | None = None
        oof_preds: dict[str, dict[str, np.ndarray]] = {}
        self._experts: dict[str, Any] = {}
        self._expert_kinds: dict[str, str] = {}
        self._expert_uses_inter: dict[str, bool] = {}

        if resolved_mode in ("frozen", "lora_text"):
            _maybe_warn_frozen_text(resolved_mode, self.text_cols_, resolved_device)
            use_lora = resolved_mode == "lora_text"
            backbone, tokenizer = LLMDecisionBackbone.from_pretrained(
                self.backbone_model,
                adapter_path=self.backbone_adapter,
                use_lora=use_lora,
                lora_r=self.llm_lora_r,
                lora_alpha=self.llm_lora_alpha,
                fp8=self.llm_fp8 and not use_lora,
                device=resolved_device,
            )
            codec = RowTextCodec(tokenizer, max_tokens=self.llm_max_tokens)
            all_items = codec.encode_dataframe(df, self.num_cols_, self.cat_cols_, self.text_cols_)
            self._llm_backbone = backbone
            self._llm_codec = codec

            if resolved_mode == "frozen":
                h_all = extract_llm_features(
                    backbone, codec, all_items, k_ut=self.llm_loops, device=resolved_device
                )
            else:
                ti0, vi0 = splits[0]
                ple_llm = PLETabularPreprocessor(self.num_cols_, self.cat_cols_, n_bins=plan.ple_n_bins).fit(df.iloc[ti0])
                f_all = ple_llm.transform(df)
                tr_items = [all_items[int(i)] for i in ti0]
                ev_items = [all_items[int(i)] for i in vi0]
                pool, head, llm_ev = train_llm_decision_backbone(
                    backbone,
                    codec,
                    tr_items,
                    ev_items,
                    f_all["x_ple"][ti0],
                    f_all["x_cat"][ti0],
                    f_all["x_ple"][vi0],
                    f_all["x_cat"][vi0],
                    y_norm[ti0],
                    y_norm[vi0],
                    ple_llm.cat_cardinalities_,
                    task="regression",
                    k_ut=self.llm_loops,
                    epochs=self.llm_epochs,
                    lr=self.llm_lr,
                    device=resolved_device,
                    seed=self.random_state,
                )
                self._llm_ple = ple_llm
                self._llm_pool = pool
                self._llm_head = head
                full_llm = predict_llm_decision_backbone(
                    backbone,
                    codec,
                    pool,
                    head,
                    all_items,
                    f_all["x_ple"],
                    f_all["x_cat"],
                    k_ut=self.llm_loops,
                    task="regression",
                    device=resolved_device,
                )
                full_llm["y_mean"][vi0] = llm_ev["y_mean"]
                full_llm["quantiles"][vi0] = llm_ev["quantiles"]
                oof_preds["llm_lora"] = full_llm
                self._expert_kinds["llm_lora"] = "llm_lora"
                self._expert_uses_inter["llm_lora"] = False

        if self.enable_tabm and (self.num_cols_ or self.cat_cols_ or h_all is not None):
            for spec in plan.tabm_specs:
                use_int = bool(spec["use_interactions"] and self._inter is not None)
                df_in = df_inter if use_int else df
                n_cols = inter_num_cols if use_int else self.num_cols_
                ens = fit_tabm_ensemble(
                    df_in,
                    y_norm,
                    None,
                    n_cols,
                    self.cat_cols_,
                    task="regression",
                    h_train=h_all,
                    n_folds=eff_folds,
                    n_bins=plan.ple_n_bins,
                    splits=splits,
                    d_model=spec["d_model"],
                    n_blocks=spec["n_blocks"],
                    k=spec["k"],
                    dropout=spec["dropout"],
                    seed=self.random_state + int(spec["seed_offset"]),
                    device=resolved_device,
                )
                name = str(spec["name"])
                self._experts[name] = serialize_tabm_ensemble(ens)
                self._expert_kinds[name] = "tabm"
                self._expert_uses_inter[name] = use_int
                oof_preds[name] = ens["oof_pred"]

        if self.enable_tabr and (self.num_cols_ or self.cat_cols_ or h_all is not None):
            for spec in plan.tabr_specs:
                use_int = bool(spec["use_interactions"] and self._inter is not None)
                df_in = df_inter if use_int else df
                n_cols = inter_num_cols if use_int else self.num_cols_
                ens = fit_tabr_ensemble(
                    df_in,
                    y_norm,
                    None,
                    n_cols,
                    self.cat_cols_,
                    task="regression",
                    h_train=h_all,
                    n_folds=eff_folds,
                    n_bins=plan.ple_n_bins,
                    splits=splits,
                    d_main=spec["d_main"],
                    top_k=spec["top_k"],
                    dropout=spec["dropout"],
                    seed=self.random_state + int(spec["seed_offset"]),
                    device=resolved_device,
                )
                name = str(spec["name"])
                self._experts[name] = serialize_tabr_ensemble(ens)
                self._expert_kinds[name] = "tabr"
                self._expert_uses_inter[name] = use_int
                oof_preds[name] = ens["oof_pred"]

        if self.enable_realmlp and (self.num_cols_ or self.cat_cols_):
            rmlp_variants = [("realmlp", "silu", plan.tabm_dropout, 53)]
            if self.preset in ("balanced", "best"):
                rmlp_variants.append(("realmlp_mish", "mish", min(0.35, plan.tabm_dropout + 0.08), 89))
            for rname, ract, rdrop, rseed in rmlp_variants:
                rmlp_ens = fit_realmlp_ensemble(
                    df_inter if self._inter is not None else df,
                    y_norm,
                    inter_num_cols if self._inter is not None else self.num_cols_,
                    self.cat_cols_,
                    task="regression",
                    n_folds=eff_folds,
                    n_bins=plan.ple_n_bins,
                    splits=splits,
                    hidden_dim=plan.tabm_d_block,
                    n_layers=max(2, plan.tabm_n_blocks),
                    dropout=rdrop,
                    activation=ract,
                    seed=self.random_state + rseed,
                    device=resolved_device,
                )
                self._experts[rname] = serialize_realmlp_ensemble(rmlp_ens)
                self._expert_kinds[rname] = "realmlp"
                self._expert_uses_inter[rname] = self._inter is not None
                oof_preds[rname] = rmlp_ens["oof_pred"]

        if self.enable_ridge_ple and (self.num_cols_ or self.cat_cols_):
            ridge_models: list[RidgePLEHead] = []
            oof_ym = np.zeros(len(df), dtype=np.float64)
            oof_q = np.zeros((len(df), len(QUANTILES_9)), dtype=np.float64)
            for ti, vi in splits:
                m = RidgePLEHead(self.num_cols_, self.cat_cols_, n_bins=plan.ple_n_bins).fit(
                    df.iloc[ti].reset_index(drop=True), y_norm[ti]
                )
                ridge_models.append(m)
                p = m.predict(df.iloc[vi].reset_index(drop=True))
                oof_ym[vi] = p["y_mean"]
                oof_q[vi] = p["quantiles"]
            self._experts["ridge_ple"] = ridge_models
            self._expert_kinds["ridge_ple"] = "kfold_reg"
            self._expert_uses_inter["ridge_ple"] = False
            oof_preds["ridge_ple"] = {"y_mean": oof_ym, "quantiles": oof_q}

        if self.enable_kernel_ple and plan.use_gp_experts and (self.num_cols_ or self.cat_cols_):
            kple_m, loo_k = KernelPLEHead(
                self.num_cols_, self.cat_cols_, n_bins=plan.ple_n_bins, max_points=self.gp_max_rows
            ).fit_with_loo(
                df, y_norm, normalizer=target_norm, device=resolved_device, seed=self.random_state
            )
            self._experts["kernel_ple"] = kple_m
            self._expert_kinds["kernel_ple"] = "single_reg"
            self._expert_uses_inter["kernel_ple"] = False
            oof_preds["kernel_ple"] = loo_k

        if self.enable_gp and plan.use_gp_experts and self.num_cols_:
            if self.cat_cols_:
                gp: MultiScaleARDGP | MixedMultiScaleARDGP = MixedMultiScaleARDGP(
                    self.num_cols_, self.cat_cols_, max_points=self.gp_max_rows
                )
            else:
                gp = MultiScaleARDGP(self.num_cols_, max_points=self.gp_max_rows)
            gp, loo_gp = gp.fit_with_loo(
                df,
                y_norm,
                steps=plan.gp_steps,
                device=resolved_device,
                seed=self.random_state,
            )
            self._experts["gp"] = gp
            self._expert_kinds["gp"] = "single_gp"
            self._expert_uses_inter["gp"] = False
            oof_preds["gp"] = loo_gp

        if not oof_preds:
            raise ValueError("At least one expert must be enabled.")

        self.expert_names_ = sorted(oof_preds.keys())
        weights, oof_rmse = calibrate_regression_blend(
            [oof_preds[name] for name in self.expert_names_],
            y_norm,
            normalizer=target_norm,
        )
        self.blend_weights_ = dict(zip(self.expert_names_, [float(w) for w in weights]))
        self.oof_rmse_ = float(oof_rmse)

        oof_mean = sum(self.blend_weights_[n] * oof_preds[n]["y_mean"] for n in self.expert_names_)
        oof_q = sum(self.blend_weights_[n] * oof_preds[n]["quantiles"] for n in self.expert_names_)
        # Re-center quantile envelope on the optimal blended point prediction
        oof_q = oof_q + (oof_mean - oof_q[:, 4])[:, None]

        self._cqr_deltas: dict[str, float] | None = None
        self._split_radii: dict[str, float] | None = None
        if self.conformal_method == "cqr":
            self._cqr_deltas = fit_cqr_deltas(y_norm, oof_q)
        elif self.conformal_method == "split":
            self._split_radii = fit_split_conformal_radii(y_norm, oof_mean)

        self._is_fitted = True
        return self

    def _predict_norm(self, X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._check_is_fitted()
        df_orig = ensure_dataframe(X)
        df_inter = self._inter.transform(df_orig) if self._inter is not None else df_orig

        h_llm: np.ndarray | None = None
        items: list[dict[str, Any]] | None = None
        if self.resolved_mode_ in ("frozen", "lora_text") and self._llm_backbone is not None and self._llm_codec is not None:
            items = self._llm_codec.encode_dataframe(df_orig, self.num_cols_, self.cat_cols_, self.text_cols_)
            if self.resolved_mode_ == "frozen":
                h_llm = extract_llm_features(
                    self._llm_backbone, self._llm_codec, items, k_ut=self.llm_loops, device=self._resolved_device
                )

        blended_mean = np.zeros(len(df_orig), dtype=np.float64)
        blended_q = np.zeros((len(df_orig), len(QUANTILES_9)), dtype=np.float64)

        for name in self.expert_names_:
            w = self.blend_weights_[name]
            if w <= 0.0:
                continue
            kind = self._expert_kinds[name]
            df_in = df_inter if self._expert_uses_inter.get(name, False) else df_orig
            if kind == "tabm":
                ens = deserialize_tabm_ensemble(self._experts[name], device=self._resolved_device)
                out = predict_tabm_ensemble(ens, df_in, h_llm=h_llm, device=self._resolved_device)
            elif kind == "tabr":
                ens = deserialize_tabr_ensemble(self._experts[name], device=self._resolved_device)
                out = predict_tabr_ensemble(ens, df_in, h_llm=h_llm, device=self._resolved_device)
            elif kind == "realmlp":
                ens = deserialize_realmlp_ensemble(self._experts[name], device=self._resolved_device)
                out = predict_realmlp_ensemble(ens, df_in, device=self._resolved_device)
            elif kind == "single_reg":
                out = self._experts[name].predict(df_in)
            elif kind == "single_gp":
                out = self._experts[name].predict(df_in, device=self._resolved_device)
            elif kind == "kfold_reg":
                preds = [m.predict(df_in) for m in self._experts[name]]
                out = {
                    "y_mean": np.mean([p["y_mean"] for p in preds], axis=0),
                    "quantiles": np.mean([p["quantiles"] for p in preds], axis=0),
                }
            elif kind == "kfold_gp":
                preds = [m.predict(df_in, device=self._resolved_device) for m in self._experts[name]]
                out = {
                    "y_mean": np.mean([p["y_mean"] for p in preds], axis=0),
                    "quantiles": np.mean([p["quantiles"] for p in preds], axis=0),
                }
            elif kind == "llm_lora" and items is not None and self._llm_ple is not None:
                feats = self._llm_ple.transform(df_orig)
                out = predict_llm_decision_backbone(
                    self._llm_backbone,  # type: ignore[arg-type]
                    self._llm_codec,  # type: ignore[arg-type]
                    self._llm_pool,
                    self._llm_head,
                    items,
                    feats["x_ple"],
                    feats["x_cat"],
                    k_ut=self.llm_loops,
                    task="regression",
                    device=self._resolved_device,
                )
            else:
                continue
            blended_mean += w * out["y_mean"]
            blended_q += w * out["quantiles"]

        return blended_mean, blended_q

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict point estimates on the original target scale."""
        blended_mean, _ = self._predict_norm(X)
        return self.target_normalizer_.inverse_transform(blended_mean)

    def predict_quantiles(self, X: pd.DataFrame | np.ndarray) -> dict[str, np.ndarray]:
        """Predict calibrated quantiles on the original target scale.

        Returns a dictionary mapping quantile names (``"q05"``, ``"q25"``,
        ``"q50"``, ``"q75"``, ``"q95"``) to 1-D NumPy arrays of length ``len(X)``.
        """
        blended_mean, blended_q = self._predict_norm(X)
        blended_q = blended_q + (blended_mean - blended_q[:, 4])[:, None]
        if self._cqr_deltas is not None:
            q5_norm = apply_cqr_deltas(
                blended_q,
                self._cqr_deltas["delta_90"],
                self._cqr_deltas["delta_50"],
            )
        elif self._split_radii is not None:
            q5_norm = apply_split_conformal_radii(
                blended_mean,
                self._split_radii["r_90"],
                self._split_radii["r_50"],
            )
        else:
            q5_norm = blended_q[:, QUANTILES_5_IDX]

        q5_raw = self.target_normalizer_.inverse_transform(q5_norm)
        q5_raw = np.maximum.accumulate(q5_raw, axis=1)
        return {
            f"q{int(round(q * 100)):02d}": q5_raw[:, idx]
            for idx, q in enumerate(QUANTILES_5)
        }

    def score(self, X: pd.DataFrame | np.ndarray, y: np.ndarray | pd.Series | list[float]) -> float:
        """Return coefficient of determination (R2) on ``(X, y)``."""
        return float(r2_score(np.asarray(y, dtype=np.float64), self.predict(X)))

    def _serialize_state(self) -> dict[str, Any]:
        return {
            "estimator_class": self.__class__.__name__,
            "params": self.get_params(),
            "num_cols_": self.num_cols_,
            "cat_cols_": self.cat_cols_,
            "text_cols_": self.text_cols_,
            "_inter_num_cols": self._inter_num_cols,
            "_inter": self._inter,
            "resolved_mode_": self.resolved_mode_,
            "auto_plan_": self.auto_plan_,
            "feature_names_in_": self.feature_names_in_,
            "target_normalizer_": self.target_normalizer_,
            "expert_names_": self.expert_names_,
            "blend_weights_": self.blend_weights_,
            "oof_rmse_": self.oof_rmse_,
            "_cqr_deltas": self._cqr_deltas,
            "_split_radii": self._split_radii,
            "_experts": copy.deepcopy(self._experts),
            "_expert_kinds": dict(self._expert_kinds),
            "_expert_uses_inter": dict(self._expert_uses_inter),
        }

    def _deserialize_state(self, payload: dict[str, Any]) -> None:
        profile, resolved_device = self._resolve_hardware(self.device)
        self.hardware_profile_ = profile
        self._resolved_device = resolved_device
        self.num_cols_ = payload["num_cols_"]
        self.cat_cols_ = payload["cat_cols_"]
        self.text_cols_ = payload["text_cols_"]
        self._inter_num_cols = payload["_inter_num_cols"]
        self._inter = payload["_inter"]
        self.resolved_mode_ = payload["resolved_mode_"]
        self.auto_plan_ = payload["auto_plan_"]
        self.feature_names_in_ = payload["feature_names_in_"]
        self.target_normalizer_ = payload["target_normalizer_"]
        self.expert_names_ = payload["expert_names_"]
        self.blend_weights_ = payload["blend_weights_"]
        self.oof_rmse_ = payload["oof_rmse_"]
        self._cqr_deltas = payload["_cqr_deltas"]
        self._split_radii = payload["_split_radii"]
        self._experts = payload["_experts"]
        self._expert_kinds = payload["_expert_kinds"]
        self._expert_uses_inter = payload["_expert_uses_inter"]
        self._is_fitted = True
