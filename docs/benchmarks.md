# Benchmarks: Saccade vs. XGBoost, TabPFN v2, TabICL & AutoGluon

This document reports Saccade's held-out test performance against four strong baselines — **XGBoost**, **TabPFN v2**, **TabICL**, and **AutoGluon** — across 6 public datasets covering both pure tabular and multimodal (tabular + free-text) tasks.

---

## Evaluation Protocol

- **Identical splits**: Every dataset is split into `train` (85%) and untouched `test` (15%) with `random_state=42` (`--max-rows 3000`). All preprocessing, OOF ensembling, temperature scaling, and conformal calibration are fit strictly inside `train`.
- **Competitors**:
  - **Saccade (`preset="balanced"`, `mode="auto"`)**: Pure neural + continuous math (`tabular_only` on tabular datasets; `lora_text` with `ByteDance/Ouro-2.6B`, `llm_epochs=3`, `llm_max_tokens=256` on multimodal datasets).
  - **XGBoost**: Tuned `XGBClassifier` / `XGBRegressor` with early stopping + 5-quantile `reg:quantileerror`, augmented with TF-IDF + TruncatedSVD (32 components) on free-text columns.
  - **TabPFN v2**: Open-weights `TabPFNClassifier` / `TabPFNRegressor` (`ModelVersion.V2`) with native quantile predictions, augmented with TF-IDF + SVD on free-text columns.
  - **TabICL**: `TabICLClassifier` / `TabICLRegressor` (v2) with native quantile predictions, augmented with TF-IDF + SVD on free-text columns.
  - **AutoGluon**: `TabularPredictor` (`presets="medium_quality"`, `time_limit=60s`) with native text handling and `problem_type="quantile"` for 5-quantile intervals.

---

## Held-Out Test Results

### Classification (Accuracy ↑ / ROC-AUC ↑ / NLL ↓)

| Dataset (`n_test`) | Metric | Saccade | XGBoost | TabPFN v2 | TabICL | AutoGluon |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **German Credit** (`150`, tabular) | Accuracy | 74.00% | 71.33% | 76.00% | 76.67% | **80.00%** |
| | ROC-AUC | 0.7795 | 0.7805 | **0.8004** | 0.7998 | 0.7968 |
| | NLL | 0.5091 | 0.5099 | **0.4816** | 0.4845 | 0.4975 |
| **Adult Income** (`450`, tabular) | Accuracy | 86.44% | 86.44% | 84.67% | 85.33% | **86.89%** |
| | ROC-AUC | **0.9266** | 0.9221 | 0.9224 | 0.9263 | 0.9252 |
| | NLL | 0.2937 | 0.2945 | 0.2954 | 0.2909 | **0.2888** |
| **Women's Reviews** (`450`, multimodal) | Accuracy | **67.78%** | 56.67% | 60.22% | 61.56% | 58.89% |
| | ROC-AUC | **0.8834** | 0.7688 | 0.7990 | 0.8026 | 0.8093 |
| | NLL | **0.8576** | 1.0237 | 0.9740 | 0.9630 | 0.9698 |

### Regression (RMSE ↓ / R² ↑ / Winkler90 ↓ / Cov90)

| Dataset (`n_test`) | Metric | Saccade | XGBoost | TabPFN v2 | TabICL | AutoGluon |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **California Housing** (`450`, tabular) | RMSE | 0.4527 | 0.5326 | **0.4509** | 0.4690 | 0.5256 |
| | R² | 0.8433 | 0.7831 | **0.8446** | 0.8319 | 0.7888 |
| | Winkler90 | 2.1396 | 2.6793 | 1.5595 | **1.5509** | 2.3566 |
| | Cov90 (target 90%) | **90.2%** | 84.0% | **90.7%** | 91.8% | 86.2% |
| **Ames Housing** (`219`, tabular) | RMSE | 24,733 | 26,937 | 26,438 | **22,706** | 27,102 |
| | R² | 0.9246 | 0.9106 | 0.9139 | **0.9365** | 0.9095 |
| | Winkler90 | 83,133 | 163,697 | **81,047** | 82,737 | 115,483 |
| | Cov90 (target 90%) | **90.4%** | 76.3% | 89.5% | 89.5% | 88.6% |
| **Wine Points** (`450`, multimodal) | RMSE | **1.6221** | 2.1517 | 2.0734 | 2.0273 | 1.8745 |
| | R² | **0.7290** | 0.5231 | 0.5572 | 0.5767 | 0.6381 |
| | Winkler90 | 8.1363 | 10.3853 | 8.8689 | **8.0944** | 8.5147 |

---

## Reproducing Locally

```bash
uv sync --extra llm --extra benchmark
uv run python -m benchmarks.run_benchmarks \
  --datasets german_credit adult_income womens_reviews california_housing ames_housing wine_points \
  --models saccade xgboost tabpfn tabicl autogluon \
  --preset balanced \
  --max-rows 3000 \
  --ag-time-limit 60 \
  --output benchmark_results.json
```

See [`benchmarks/README.md`](../benchmarks/README.md) for all CLI options.
