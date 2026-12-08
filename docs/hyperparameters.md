# Hyperparameter Guide

Saccade exposes its full modeling pipeline through scikit-learn-compatible keyword constructor arguments on `SaccadeClassifier` and `SaccadeRegressor`. Every parameter can be inspected with `get_params()` and updated with `set_params(...)`.

---

## 1. Execution & Mode

| Parameter | Default | Description |
| --- | --- | --- |
| `mode` | `"auto"` | `"auto"` selects `"tabular_only"` when no free-text columns exist, `"lora_text"` on CUDA or `"frozen"` on CPU when text is present. When `"frozen"` is used on free-text columns, Saccade emits a `SaccadeHintWarning` suggesting `"lora_text"` for higher quality (silenceable via `warnings.filterwarnings("ignore", category=SaccadeHintWarning)`). |
| `preset` | `"balanced"` | Controls the smart auto-mode budget and micro-portfolio: `"fast"` (3 folds, 1 TabM + 1 TabR + 1 RealMLP + GP/PLE kernels), `"balanced"` (5 folds, 2 TabM + 1 TabR + 2 RealMLP (`silu`/`mish`) + GP/PLE kernels), or `"best"` (5 folds, 3 TabM + 2 TabR + 2 RealMLP + GP/PLE kernels). |
| `n_folds` | `None` | Number of cross-validation folds for 100%-data OOF calibration. `None` resolves automatically from `preset` (`3` for `fast`, `5` for `balanced`/`best`). |
| `device` | `"auto"` | `"auto"`, `"cpu"`, or `"cuda"`. |
| `random_state` | `42` | Global seed for CV splits, weight initialization, and training. |

---

## 2. Expert Toggles

Saccade automatically learns simplex blend weights across enabled experts, so disabling an expert is only needed when optimizing for speed or running ablations.

| Parameter | Default | Description |
| --- | --- | --- |
| `enable_tabm` | `True` | BatchEnsemble MLP with periodic numerical embeddings and multi-quantile regression head. |
| `enable_tabr` | `True` | Retrieval-augmented neural network with attention over training neighbors. |
| `enable_realmlp` | `True` | RealMLP with learnable `ScalingLayer`, `NTKLinear`, `ParametricActivation` (`silu`/`mish`), PLR, and OOF target encoding. |
| `enable_gp` | `True` | Multi-scale ARD Gaussian Process (regression: exact LOO Matérn-3/2 + Matérn-1/2; classification: K-fold Matérn + Linear ARD kernel). Skipped automatically if `n_rows > gp_max_rows`. |
| `enable_kernel_ple` | `True` | RBF/Laplacian Kernel Ridge (regression) or multi-scale Nyström logistic classifier (classification) over PLE features. Skipped automatically if `n_rows > gp_max_rows`. |
| `enable_ridge_ple` | `True` | Fast L2-regularized linear head over PLE + one-hot features. |
| `gp_max_rows` | `4000` | Row-count threshold above which GP and kernel-PLE experts are skipped automatically (capped at `2000` under `preset="fast"`). |
| `gp_steps` | `None` | *(Regressor only)* Optimization steps for ARD GP marginal log-likelihood (`None` resolves to `120` for `fast`, `220` for `balanced`/`best`). |

---

## 3. Preprocessing & Targets

| Parameter | Default | Applies to | Description |
| --- | --- | --- | --- |
| `ple_n_bins` | `None` | Both | Number of quantile bins per numeric feature for Piecewise Linear Encoding (`None` resolves to `16` / `24` / `32` for small / medium / large datasets). |
| `enable_interactions` | `"auto"` | Both | Add top-correlated pairwise sums, differences, log-ratios, and products. `"auto"` enables interactions when `2 <= n_num <= 20` on `balanced`/`best`. Pass `True` or `False` to override. |
| `max_interactions` | `16` | Both | Maximum number of interaction features retained when interactions are enabled. |
| `target_transform` | `"auto"` | Regressor | `"auto"` applies `log1p` when `y > 0` and (`skew > 1.0` or `p95 / p05 > 10.0`); `"log1p"` forces log transform; `"none"` disables it. |
| `conformal_method` | `"cqr"` | Regressor | `"cqr"` (Conformalized Quantile Regression, recommended), `"split"` (symmetric split conformal), or `"none"`. |

---

## 4. Neural Expert Hyperparameters (Auto-Resolved when `None`)

All neural capacity parameters default to `None` and are resolved automatically by `resolve_auto_plan()` based on dataset size (`small`: `< 1000` rows, `medium`: `1000–5000` rows, `large`: `> 5000` rows) and `preset`. Any explicit value overrides the heuristic.

| Parameter | Default | Auto (`small` / `medium` / `large`) | Guidance |
| --- | --- | --- | --- |
| `tabm_k` | `None` | `8` (`fast`) / `16` (`balanced`, `best`) | Number of BatchEnsemble members in TabM. |
| `tabm_d_block` | `None` | `128` / `256` / `384` | Hidden width for TabM residual blocks (also used as RealMLP `hidden_dim`). |
| `tabm_n_blocks` | `None` | `2` / `3` / `3` | Number of residual blocks for TabM (also used as RealMLP `n_layers`, minimum `2`). |
| `tabm_dropout` | `None` | `0.25` / `0.15` / `0.10` | Dropout probability for TabM (and base dropout for RealMLP). |
| `tabr_d_main` | `None` | `128` / `192` / `256` | Latent retrieval embedding width for TabR. |
| `tabr_k_neighbors` | `None` | `<= 32` / `32` / `48` | Number of nearest training neighbors attended to (clamped to `n_rows // 3`). |
| `tabr_dropout` | `None` | `0.25` / `0.20` / `0.15` | Dropout probability for TabR. |

---

## 5. Optional LLM Multimodal Backbone (`[llm]` extra)

Used only when `mode` resolves to `"frozen"` or `"lora_text"`.

| Parameter | Default | Description |
| --- | --- | --- |
| `backbone_model` | `"ByteDance/Ouro-2.6B"` | Hugging Face repo ID or local path to the supported `ByteDance/Ouro-2.6B` checkpoint. |
| `backbone_adapter` | `None` | Optional path or Hub ID of an existing PEFT LoRA adapter to merge onto `backbone_model`. |
| `llm_loops` | `2` | Number of recurrent Universal Transformer loops executed by the Ouro backbone. |
| `llm_lora_r` | `32` | LoRA rank (`mode="lora_text"`). |
| `llm_lora_alpha` | `64` | LoRA scaling factor (`mode="lora_text"`). |
| `llm_epochs` | `4` | Fine-tuning epochs for `mode="lora_text"`. |
| `llm_lr` | `6e-5` | AdamW learning rate for LoRA adapters. |
| `llm_max_tokens` | `512` | Maximum sequence length for serialized text rows. |
| `llm_fp8` | `False` | Enable native FP8 linear quantization on SM 8.9+ CUDA GPUs (`mode="frozen"`). |

---

## 6. Fitted Attributes & Persistence

After calling `fit(X, y)`, estimators expose:
- `blend_weights_`: Dictionary mapping each expert name in `expert_names_` to its learned simplex weight.
- `auto_plan_`: Resolved `AutoPlan` dataclass (inspectable via `est.auto_plan_.to_dict()`).
- `hardware_profile_`: Detected `HardwareProfile` dataclass.
- `resolved_mode_`: Effective execution mode (`"tabular_only"`, `"frozen"`, or `"lora_text"`).
- `temperature_` *(Classifier)*: Post-hoc calibrated softmax temperature.
- `oof_rmse_` *(Regressor)*: Blended out-of-fold RMSE on the original target scale.

Use `est.save("path/to/model.pt")` and `SaccadeClassifier.load(...)` / `SaccadeRegressor.load(...)` to persist and reload fitted tabular estimators. Note that for multimodal runs, LLM backbone weights are not bundled inside the `.pt` checkpoint.
