# Saccade

**[Leer en Español](README.es.md)**

**Saccade** is a pure-neural Python library for tabular and multimodal (tabular + free-text) classification and regression. Built on PyTorch with a familiar scikit-learn-style API (`SaccadeClassifier` and `SaccadeRegressor`), Saccade delivers calibrated probabilities, conformalized predictive quantiles, and hardware-adaptive execution on both CPU and GPU — with zero decision trees.

---

## Key Features

- **Pure-neural & continuous math**: Combines **RealMLP** (scaling + NTK layers with periodic embeddings), **TabM** (BatchEnsemble MLP with periodic numerical embeddings), **TabR** (retrieval-augmented neural network), **Multi-Scale ARD Gaussian Processes**, and **PLE + Kernel/Ridge** heads. No XGBoost or gradient-boosted decision trees inside the library.
- **Multimodal ready (optional LLM decision backbone)**: Automatically detects free-text columns and converts **`ByteDance/Ouro-2.6B`** into a 0-output-token decision encoder via frozen embeddings (with optional native FP8 quantization) or LoRA fine-tuning with learned attention pooling.
- **Calibrated uncertainty out of the box**:
  - Classification: out-of-fold simplex ensembling + post-hoc temperature scaling for well-calibrated probabilities.
  - Regression: native 9-quantile neural prediction (`q05`–`q95`) with **Conformalized Quantile Regression (CQR)** returning 5 calibrated quantiles (`q05`, `q25`, `q50`, `q75`, `q95`) for valid predictive intervals.
- **Smart `auto` mode & presets (`fast` / `balanced` / `best`)**: Trains across **100% of `X_train`** with shared K-fold out-of-fold (OOF) calibration, adapts network capacity/regularization/interactions to dataset size, and uses OOF simplex blending over a compact portfolio of complementary experts.
- **Scikit-learn-style API & XGBoost-like configurability**: `fit`, `predict`, `predict_proba`, `predict_quantiles`, `score`, `get_params`, `set_params`, `save`, and `load`. Every auto-resolved hyperparameter can also be overridden explicitly.
- **Hardware-adaptive**: Automatically detects CPU vs. CUDA, available VRAM, and optimal mixed precision (`bfloat16` / `float16` / `float32`). Pure tabular mode (`mode="tabular_only"`) runs anywhere with zero language-model dependencies.

---

## Installation

### Core library (pure tabular, CPU or GPU)

Install from a local checkout using `uv` (recommended) or `pip`:

```bash
uv sync
# or with pip
pip install -e .
```

### Optional extras

| Extra | Purpose | Install command |
| --- | --- | --- |
| `llm` | Multimodal free-text fusion with the `ByteDance/Ouro-2.6B` decision backbone (`transformers`, `peft`, `accelerate`, `safetensors`) | `uv sync --extra llm` (or `pip install -e ".[llm]"`) |
| `benchmark` | Multi-model benchmark suite vs. XGBoost, TabPFN v2, TabICL & AutoGluon (`xgboost`, `tabpfn`, `tabicl`, `autogluon`, `datasets`, `pyarrow`) | `uv sync --extra benchmark` (or `pip install -e ".[benchmark]"`) |
| `dev` | Unit tests and linting (`pytest`, `ruff`) | `uv sync --extra dev` (or `pip install -e ".[dev]"`) |

---

## Quickstart

### Classification

```python
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from saccade import SaccadeClassifier

X, y = make_classification(n_samples=600, n_features=12, n_informative=8, random_state=42)
df = pd.DataFrame(X, columns=[f"f{i}" for i in range(12)])
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=42)

clf = SaccadeClassifier(
    mode="tabular_only",
    preset="fast",
    random_state=42,
)
clf.fit(X_train, y_train)

probs = clf.predict_proba(X_test)
preds = clf.predict(X_test)
print(f"Accuracy: {clf.score(X_test, y_test):.4f}")
print("Learned expert weights:", clf.blend_weights_)
```

### Regression with Calibrated Quantiles

```python
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from saccade import SaccadeRegressor

X, y = make_regression(n_samples=600, n_features=10, noise=15.0, random_state=42)
df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=42)

reg = SaccadeRegressor(
    mode="tabular_only",
    preset="fast",
    target_transform="auto",
    conformal_method="cqr",
    random_state=42,
)
reg.fit(X_train, y_train)

y_pred = reg.predict(X_test)
quantiles = reg.predict_quantiles(X_test)  # dict with keys q05, q25, q50, q75, q95
print(f"R2: {reg.score(X_test, y_test):.4f}")
print(f"90% interval for row 0: [{quantiles['q05'][0]:.2f}, {quantiles['q95'][0]:.2f}]")
```

### Saving and Loading

```python
clf.save("artifacts/saccade_clf.pt")
loaded = SaccadeClassifier.load("artifacts/saccade_clf.pt")
```

---

## Benchmarks: Saccade vs. XGBoost, TabPFN v2, TabICL & AutoGluon

Evaluated on 6 held-out public test sets (4 pure tabular + 2 multimodal tabular + free-text) under identical splits (`--max-rows 3000`, Saccade `preset="balanced"`, AutoGluon `medium_quality`, open-weights TabPFN v2 & TabICL, and tuned XGBoost; TF-IDF + SVD text features provided to XGBoost, TabPFN, and TabICL).

### Classification (ROC-AUC ↑ / Accuracy ↑ on held-out test)

| Dataset | Domain | Saccade | XGBoost | TabPFN v2 | TabICL | AutoGluon |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| German Credit (`n=150`) | Tabular | 0.7795 / 74.0% | 0.7805 / 71.3% | **0.8004** / 76.0% | 0.7998 / 76.7% | 0.7968 / **80.0%** |
| Adult Income (`n=450`) | Tabular | **0.9266** / 86.4% | 0.9221 / 86.4% | 0.9224 / 84.7% | 0.9263 / 85.3% | 0.9252 / **86.9%** |
| Women's Reviews (`n=450`) | Multimodal | **0.8834 / 67.8%** | 0.7688 / 56.7% | 0.7990 / 60.2% | 0.8026 / 61.6% | 0.8093 / 58.9% |

### Regression (RMSE ↓ / R² ↑ on held-out test)

| Dataset | Domain | Saccade | XGBoost | TabPFN v2 | TabICL | AutoGluon |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| California Housing (`n=450`) | Tabular | 0.4527 / 0.843 | 0.5326 / 0.783 | **0.4509 / 0.845** | 0.4690 / 0.832 | 0.5256 / 0.789 |
| Ames Housing (`n=219`) | Tabular | 24,733 / 0.925 | 26,937 / 0.911 | 26,438 / 0.914 | **22,706 / 0.936** | 27,102 / 0.910 |
| Wine Points (`n=450`) | Multimodal | **1.6221 / 0.729** | 2.1517 / 0.523 | 2.0734 / 0.557 | 2.0273 / 0.577 | 1.8745 / 0.638 |

**Key takeaway:** Saccade is **#1 by a wide margin on both multimodal datasets** (+7.4 pts AUC on Women's Reviews; +9.1 pts R² over AutoGluon and +20.6 pts R² over XGBoost on Wine Points), leads **Adult Income ROC-AUC**, beats XGBoost, AutoGluon, and TabICL on **California Housing** (within 0.002 of TabPFN v2), and beats XGBoost, TabPFN v2, and AutoGluon on **Ames Housing** with calibrated ~90% CQR interval coverage.

See [docs/benchmarks.md](docs/benchmarks.md) and [benchmarks/README.md](benchmarks/README.md) for full NLL, Winkler90, and coverage tables and how to reproduce locally.

---

## Documentation

- [Architecture](docs/architecture.md) — Deep dive into PLE preprocessing, RealMLP, TabM, TabR, ARD GP, kernel-PLE, optional LLM multimodal fusion, and CQR calibration.
- [Hyperparameter Guide](docs/hyperparameters.md) — Complete reference for tuning `SaccadeClassifier` and `SaccadeRegressor`.
- [Hardware & Performance](docs/hardware.md) — CPU vs. GPU execution, automatic hardware profiling, precision, and VRAM guidance.
- [Benchmarks](docs/benchmarks.md) — Methodology, metrics, and how to run the multi-model benchmark suite.

---

## References

Saccade implements and builds upon the following published methods in pure PyTorch:

- **RealMLP**: D. Holzmüller, L. Grinsztajn, I. Steinwart, *"Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data"*, NeurIPS 2024.
- **TabM**: Y. Gorishniy, A. Kotelnikov, A. Babenko, *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"*, ICLR 2025.
- **TabR**: Y. Gorishniy, I. Rubachev, N. Kartashev, D. Shlenskii, A. Kotelnikov, A. Babenko, *"TabR: Tabular Deep Learning Meets Nearest Neighbors"*, ICLR 2024.
- **PLE & Periodic Numerical Embeddings**: Y. Gorishniy, I. Rubachev, A. Babenko, *"On Embeddings for Numerical Features in Tabular Deep Learning"*, NeurIPS 2022.
- **BatchEnsemble**: Y. Wen, D. Tran, J. Ba, *"BatchEnsemble: An Alternative Approach to Efficient Ensemble and Lifelong Learning"*, ICLR 2020.
- **Conformalized Quantile Regression (CQR)**: Y. Romano, E. Patterson, E. J. Candès, *"Conformalized Quantile Regression"*, NeurIPS 2019.
- **Temperature Scaling**: C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, *"On Calibration of Modern Neural Networks"*, ICML 2017.
- **Gaussian Processes**: C. E. Rasmussen, C. K. I. Williams, *"Gaussian Processes for Machine Learning"*, MIT Press, 2006.
- **LoRA**: E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen, *"LoRA: Low-Rank Adaptation of Large Language Models"*, ICLR 2022.

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
