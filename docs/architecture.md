# Architecture

Saccade is a pure-neural, continuous-math ensemble designed for tabular and multimodal (tabular + free-text) supervised learning. Rather than relying on axis-aligned decision trees, Saccade combines complementary neural and kernel representations and calibrates them via out-of-fold simplex ensembling.

---

## High-Level Pipeline

```mermaid
flowchart LR
    X["Input DataFrame (Num / Cat / Text)"] --> Prep["PLE + OOF Target Encoding + Optional Interactions"]
    Prep --> RealMLP["RealMLP (ScalingLayer + NTKLinear + PLR)"]
    Prep --> TabM["TabM (BatchEnsemble MLP + Periodic Embeddings)"]
    Prep --> TabR["TabR (Retrieval-Augmented Attention)"]
    Prep --> GP["Multi-Scale ARD GP"]
    Prep --> KPLE["PLE + Kernel / Ridge Heads"]
    X -->|"Optional (frozen / lora_text)"| LLM["LLMDecisionBackbone (Ouro-2.6B)"]
    RealMLP --> Blend["OOF Simplex Blend (SLSQP)"]
    TabM --> Blend
    TabR --> Blend
    GP --> Blend
    KPLE --> Blend
    LLM --> Blend
    Blend -->|"Classification"| Temp["Temperature Scaling -> Calibrated Probabilities"]
    Blend -->|"Regression"| CQR["CQR / Split Conformal -> Point + 5 Calibrated Quantiles"]
```

---

## 1. Feature Preprocessing (`saccade.preprocessing`)

1. **Automatic column typing (`infer_column_types`)**:
   - Numeric columns: integer/float dtypes (excluding booleans).
   - Free-text columns: string/object columns whose **median character length is >= 40**.
   - Categorical columns: all remaining non-numeric columns.
   - Users can override any group explicitly via `num_cols`, `cat_cols`, and `text_cols` in `fit()`.
2. **Piecewise Linear Encoding (`PLETabularPreprocessor`) & Categorical Encoding (`CategoricalTEOHEEncoder`)**:
   - Each numeric feature is quantile-binned into `ple_n_bins` intervals (`None` by default; auto-resolved to `16` / `24` / `32` by dataset size in `resolve_auto_plan`) and encoded as a continuous piecewise-linear vector in `[0, 1]`, paired with Rank-Gauss (`QuantileTransformer`), robust-z, signed-log, and missingness indicators.
   - `CategoricalTEOHEEncoder` computes leak-free out-of-fold smoothed Bayesian target encodings (per-class for multiclass, positive-rate for binary, mean for regression) combined with one-hot indicators for low-cardinality categories (`<= 16` unique values).
3. **Optional Numerical Interactions (`NumericInteractionTransformer`)**:
   - Controlled by `enable_interactions="auto"` (enabled automatically for `2 <= n_num <= 20` on `balanced`/`best` presets).
   - Generates pairwise sums (`z_i + z_j`), differences (`z_i - z_j`), signed-log ratios (`slog_i - slog_j`), and products (`z_i * z_j`), retaining the top `max_interactions` (default `16`) ranked by absolute correlation with the training target.
4. **Target Normalization (`TargetNormalizer`)**:
   - For regression, `target_transform="auto"` applies `log1p` automatically when targets are strictly positive and right-skewed (`skew > 1.0` or `p95 / p05 > 10.0`), followed by robust median/IQR scaling. All predictions and quantiles are inverted back to the original target scale.

---

## 2. Tabular Experts (`saccade.models`)

### RealMLP (`saccade.models.realmlp`)
- Pre-tuned tabular MLP combining a learnable per-feature `ScalingLayer`, NTK-parameterized linear layers (`NTKLinear`), smooth `ParametricActivation` (`silu` and `mish` variants under `balanced`/`best`), periodic numerical embeddings (`PeriodicEmbedding`), PLE, and leak-free OOF target encoding + one-hot categoricals.
- Trained GPU-resident with 5-epoch linear warmup + cosine LR decay, adaptive weight decay, and top-3 validation checkpoint averaging.

### TabM (`saccade.models.tabm`)
- A **BatchEnsemble** MLP (`k=16` members by default in `balanced`/`best`, `8` in `fast`) sharing base weights with rank-1 per-member scaling adapters (`r`, `s`, `b`), paired with **Periodic Numerical Embeddings** (`PeriodicEmbedding`), `CategoricalTEOHEEncoder`, and SiLU residual blocks.
- For regression, TabM (as well as TabR and RealMLP) predicts **10 outputs simultaneously**: a point estimate (`y_mean`) plus 9 strictly non-crossing quantiles `QUANTILES_9 = (0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95)` trained jointly with pinball + MSE/Smooth-L1 loss.

### TabR (`saccade.models.tabr`)
- A **retrieval-augmented** neural network that encodes rows into a learned latent space, retrieves the `top_k` nearest training rows (excluding self during training, with per-epoch cached context encodings), and aggregates their labels and representations via softmax attention.
- Excels on local spatial/manifold structure (e.g., housing prices, neighborhood effects).

### Multi-Scale ARD GP & Kernel-PLE (`saccade.models.kernels`)
- **`MultiScaleARDGP` / `MixedMultiScaleARDGP`**: Exact Gaussian Process with Automatic Relevance Determination (ARD) lengthscales and multi-scale **Matérn-3/2 + Matérn-1/2** kernels, trained on 100% of `X_train` with exact closed-form analytic Leave-One-Out (`fit_with_loo`).
- **`MultiScaleARDGPClassifier`**: Multi-scale Matérn-3/2 + Matérn-1/2 + Linear ARD kernel classifier fit per fold (capped at `max_points=1000`) for unbiased OOF probability estimates.
- **`KernelPLEHead`**: RBF + Laplacian Kernel Ridge over PLE + one-hot features tuned via fast GPU/CPU eigendecomposition exact LOO (`fit_with_loo`).
- **`KernelPLEClassifier`**: Concatenated multi-scale RBF + Laplacian Nyström feature map (`128` components each) with `StandardScaler` + L2-regularized `LogisticRegressionCV`.
- **`RidgePLEHead` / `RidgePLEClassifier`**: Fast L2-regularized linear heads over PLE + one-hot features.
- Exact kernel experts are automatically gated by `gp_max_rows` (default `4000`; capped at `2000` under `preset="fast"`) so large datasets stay fast.

---

## 3. Optional Multimodal LLM Decision Backbone (`saccade.models.backbone`)

When free-text columns are present and the `[llm]` extra is installed, Saccade wraps **`ByteDance/Ouro-2.6B`** in `LLMDecisionBackbone`, dropping `lm_head` so it acts as a 0-output-token recurrent decision encoder (internally kept decoupled via `transformers` + `peft` so future releases can evolve the backbone without changing the public API):

- **Recurrent Universal Transformer loops**: Runs `llm_loops` recurrent passes with chunked gradient checkpointing and extracts pooled representations across loops.
- **`mode="frozen"`**: Extracts frozen pooled LLM representations once (optionally with native FP8 linear quantization on SM 8.9+ GPUs) and feeds them into TabM and TabR via a gated branch.
- **`mode="lora_text"`**: Attaches LoRA adapters (`llm_lora_r`, `llm_lora_alpha`) and trains `SequenceAttnPool` + `AttnPoolMultimodalHead` fused with tabular features using length-bucketed batching and CUDA `bfloat16` autocast.
- **Optional pre-trained adapter**: Pass `backbone_adapter` to initialize from an existing PEFT LoRA adapter on top of `ByteDance/Ouro-2.6B`.

When `mode="tabular_only"` (or when no text columns exist under `mode="auto"`), `transformers` and `peft` are never imported.

---

## 4. Calibration & Uncertainty (`saccade.calibration`, `saccade.quantiles`)

- **Out-of-fold simplex ensembling**: Every enabled expert produces out-of-fold (or exact analytic LOO) predictions over 100% of `X_train`. Saccade optimizes non-negative simplex weights (`sum(w) = 1`) via continuous `SLSQP` with mild L2 regularization toward uniform weights on OOF NLL (classification) or OOF RMSE (regression), automatically zeroing out experts below 1%.
- **Classification calibration**: Post-hoc scalar **temperature scaling** (`calibrate_classification_blend` / `fit_temperature`) minimizes OOF negative log-likelihood to produce sharp, well-calibrated probabilities.
- **Regression quantiles & CQR**: All neural experts, GP, and kernel/ridge heads output 9 internal quantiles (`QUANTILES_9`). Saccade blends them, re-centers the quantile envelope on the optimal `blended_mean`, slices to the 5 reported quantiles (`q05, q25, q50, q75, q95`), and applies **Conformalized Quantile Regression (CQR)** deltas (or split-conformal radii) fitted on OOF residuals, guaranteeing finite-sample marginal coverage and non-crossing monotonicity.

---

## 5. References

- **RealMLP**: D. Holzmüller, L. Grinsztajn, I. Steinwart. *"Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data."* NeurIPS 2024.
- **TabM**: Y. Gorishniy, A. Kotelnikov, A. Babenko. *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling."* ICLR 2025.
- **TabR**: Y. Gorishniy, I. Rubachev, N. Kartashev, D. Shlenskii, A. Kotelnikov, A. Babenko. *"TabR: Tabular Deep Learning Meets Nearest Neighbors."* ICLR 2024.
- **Piecewise Linear Encoding (PLE) & Periodic Numerical Embeddings**: Y. Gorishniy, I. Rubachev, A. Babenko. *"On Embeddings for Numerical Features in Tabular Deep Learning."* NeurIPS 2022.
- **BatchEnsemble**: Y. Wen, D. Tran, J. Ba. *"BatchEnsemble: An Alternative Approach to Efficient Ensemble and Lifelong Learning."* ICLR 2020.
- **Gaussian Processes**: C. E. Rasmussen, C. K. I. Williams. *"Gaussian Processes for Machine Learning."* MIT Press, 2006.
- **Conformalized Quantile Regression (CQR)**: Y. Romano, E. Patterson, E. J. Candès. *"Conformalized Quantile Regression."* NeurIPS 2019.
- **Temperature Scaling**: C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *"On Calibration of Modern Neural Networks."* ICML 2017.
- **LoRA**: E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen. *"LoRA: Low-Rank Adaptation of Large Language Models."* ICLR 2022.
