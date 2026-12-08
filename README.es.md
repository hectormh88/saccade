# Saccade

**[Read in English](README.md)**

**Saccade** es una librería de Python puramente neuronal para clasificación y regresión sobre datos tabulares y multimodales (tabulares + texto libre). Construida sobre PyTorch con una API familiar al estilo de scikit-learn (`SaccadeClassifier` y `SaccadeRegressor`), Saccade ofrece probabilidades calibradas, cuantiles predictivos conformalizados y ejecución adaptable al hardware tanto en CPU como en GPU — sin árboles de decisión.

---

## Características principales

- **Matemática continua y redes neuronales puras**: Combina **RealMLP** (capas de escalado + NTK con embeddings periódicos), **TabM** (BatchEnsemble MLP con embeddings numéricos periódicos), **TabR** (red neuronal aumentada por recuperación de vecinos), **Procesos Gaussianos ARD multiescala** y cabezas **PLE + Kernel/Ridge**. No utiliza XGBoost ni árboles de decisión dentro de la librería.
- **Preparado para datos multimodales (backbone LLM opcional)**: Detecta automáticamente columnas de texto libre y convierte **`ByteDance/Ouro-2.6B`** en un codificador de decisión sin generación de tokens, mediante embeddings congelados (con cuantización FP8 nativa opcional) o fine-tuning LoRA con *attention pooling* aprendido.
- **Incertidumbre calibrada de serie**:
  - Clasificación: ensamblado simplex *out-of-fold* + *temperature scaling* post-hoc para probabilidades bien calibradas.
  - Regresión: predicción neuronal nativa de 9 cuantiles (`q05`–`q95`) con **Conformalized Quantile Regression (CQR)** que devuelve 5 cuantiles calibrados (`q05`, `q25`, `q50`, `q75`, `q95`) para intervalos de predicción válidos.
- **Modo `auto` inteligente y presets (`fast` / `balanced` / `best`)**: Entrena con el **100% de `X_train`** mediante calibración *out-of-fold* (OOF) compartida, adapta automáticamente capacidad/regularización/interacciones al tamaño del dataset y selecciona mediante simplex OOF los mejores expertos de un micro-portfolio complementario.
- **API estilo scikit-learn e hiperparámetros configurables**: `fit`, `predict`, `predict_proba`, `predict_quantiles`, `score`, `get_params`, `set_params`, `save` y `load`. Cualquier hiperparámetro automático puede sobrescribirse manualmente.
- **Adaptable al hardware**: Detecta automáticamente CPU vs. CUDA, VRAM disponible y precisión mixta óptima (`bfloat16` / `float16` / `float32`). El modo tabular puro (`mode="tabular_only"`) funciona en cualquier equipo sin dependencias de modelos de lenguaje.

---

## Instalación

### Librería base (tabular puro, CPU o GPU)

Instala desde una copia local del repositorio con `uv` (recomendado) o `pip`:

```bash
uv sync
# o con pip
pip install -e .
```

### Extras opcionales

| Extra | Propósito | Comando de instalación |
| --- | --- | --- |
| `llm` | Fusión multimodal con texto libre usando el backbone `ByteDance/Ouro-2.6B` (`transformers`, `peft`, `accelerate`, `safetensors`) | `uv sync --extra llm` (o `pip install -e ".[llm]"`) |
| `benchmark` | Suite de comparación frente a XGBoost, TabPFN v2, TabICL y AutoGluon (`xgboost`, `tabpfn`, `tabicl`, `autogluon`, `datasets`, `pyarrow`) | `uv sync --extra benchmark` (o `pip install -e ".[benchmark]"`) |
| `dev` | Pruebas unitarias y linting (`pytest`, `ruff`) | `uv sync --extra dev` (o `pip install -e ".[dev]"`) |

---

## Inicio rápido

### Clasificación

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
print("Pesos aprendidos por experto:", clf.blend_weights_)
```

### Regresión con cuantiles calibrados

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
quantiles = reg.predict_quantiles(X_test)  # dict con claves q05, q25, q50, q75, q95
print(f"R2: {reg.score(X_test, y_test):.4f}")
print(f"Intervalo 90% fila 0: [{quantiles['q05'][0]:.2f}, {quantiles['q95'][0]:.2f}]")
```

### Guardar y cargar modelos

```python
clf.save("artifacts/saccade_clf.pt")
loaded = SaccadeClassifier.load("artifacts/saccade_clf.pt")
```

---

## Benchmarks: Saccade vs. XGBoost, TabPFN v2, TabICL y AutoGluon

Evaluado en 6 conjuntos de prueba públicos (*held-out test*: 4 tabulares puros + 2 multimodales con texto libre) bajo exactamente los mismos splits (`--max-rows 3000`, Saccade `preset="balanced"`, AutoGluon `medium_quality`, TabPFN v2 y TabICL de pesos abiertos, y XGBoost ajustado; con TF-IDF + SVD para texto en XGBoost, TabPFN y TabICL).

### Clasificación (ROC-AUC ↑ / Accuracy ↑ en test)

| Dataset | Dominio | Saccade | XGBoost | TabPFN v2 | TabICL | AutoGluon |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| German Credit (`n=150`) | Tabular | 0.7795 / 74.0% | 0.7805 / 71.3% | **0.8004** / 76.0% | 0.7998 / 76.7% | 0.7968 / **80.0%** |
| Adult Income (`n=450`) | Tabular | **0.9266** / 86.4% | 0.9221 / 86.4% | 0.9224 / 84.7% | 0.9263 / 85.3% | 0.9252 / **86.9%** |
| Women's Reviews (`n=450`) | Multimodal | **0.8834 / 67.8%** | 0.7688 / 56.7% | 0.7990 / 60.2% | 0.8026 / 61.6% | 0.8093 / 58.9% |

### Regresión (RMSE ↓ / R² ↑ en test)

| Dataset | Dominio | Saccade | XGBoost | TabPFN v2 | TabICL | AutoGluon |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| California Housing (`n=450`) | Tabular | 0.4527 / 0.843 | 0.5326 / 0.783 | **0.4509 / 0.845** | 0.4690 / 0.832 | 0.5256 / 0.789 |
| Ames Housing (`n=219`) | Tabular | 24,733 / 0.925 | 26,937 / 0.911 | 26,438 / 0.914 | **22,706 / 0.936** | 27,102 / 0.910 |
| Wine Points (`n=450`) | Multimodal | **1.6221 / 0.729** | 2.1517 / 0.523 | 2.0734 / 0.557 | 2.0273 / 0.577 | 1.8745 / 0.638 |

**Conclusión:** Saccade es **#1 por amplio margen en ambos datasets multimodales** (+7.4 pts de AUC en Women's Reviews; +9.1 pts de R² sobre AutoGluon y +20.6 pts sobre XGBoost en Wine Points), lidera en **ROC-AUC en Adult Income**, supera a XGBoost, AutoGluon y TabICL en **California Housing** (a 0.002 de TabPFN v2) y supera a XGBoost, TabPFN v2 y AutoGluon en **Ames Housing** con cobertura CQR calibrada (~90%).

Consulta [docs/benchmarks.md](docs/benchmarks.md) y [benchmarks/README.md](benchmarks/README.md) para las tablas completas (NLL, Winkler90, cobertura) y cómo reproducirlo localmente.

---

## Documentación (en inglés)

- [Arquitectura](docs/architecture.md) — Detalle de PLE, RealMLP, TabM, TabR, ARD GP, kernel-PLE, fusión multimodal con LLM y calibración CQR.
- [Guía de hiperparámetros](docs/hyperparameters.md) — Referencia completa para ajustar `SaccadeClassifier` y `SaccadeRegressor`.
- [Hardware y rendimiento](docs/hardware.md) — Ejecución en CPU vs. GPU, detección automática de hardware, precisión y gestión de VRAM.
- [Benchmarks](docs/benchmarks.md) — Metodología, métricas y cómo ejecutar la suite de benchmarks multimodelo.

---

## Referencias

Saccade implementa desde cero en PyTorch puro y combina los siguientes métodos publicados:

- **RealMLP**: D. Holzmüller, L. Grinsztajn, I. Steinwart, *"Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data"*, NeurIPS 2024.
- **TabM**: Y. Gorishniy, A. Kotelnikov, A. Babenko, *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"*, ICLR 2025.
- **TabR**: Y. Gorishniy, I. Rubachev, N. Kartashev, D. Shlenskii, A. Kotelnikov, A. Babenko, *"TabR: Tabular Deep Learning Meets Nearest Neighbors"*, ICLR 2024.
- **PLE y embeddings numéricos periódicos**: Y. Gorishniy, I. Rubachev, A. Babenko, *"On Embeddings for Numerical Features in Tabular Deep Learning"*, NeurIPS 2022.
- **BatchEnsemble**: Y. Wen, D. Tran, J. Ba, *"BatchEnsemble: An Alternative Approach to Efficient Ensemble and Lifelong Learning"*, ICLR 2020.
- **Conformalized Quantile Regression (CQR)**: Y. Romano, E. Patterson, E. J. Candès, *"Conformalized Quantile Regression"*, NeurIPS 2019.
- **Temperature Scaling**: C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, *"On Calibration of Modern Neural Networks"*, ICML 2017.
- **Procesos Gaussianos**: C. E. Rasmussen, C. K. I. Williams, *"Gaussian Processes for Machine Learning"*, MIT Press, 2006.
- **LoRA**: E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen, *"LoRA: Low-Rank Adaptation of Large Language Models"*, ICLR 2022.

---

## Licencia

Licencia Apache 2.0. Consulta [LICENSE](LICENSE).
