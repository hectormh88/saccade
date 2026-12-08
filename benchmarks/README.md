# Saccade Benchmark Suite

This optional companion package downloads public datasets on demand (no raw dataset files are committed to the repository) and evaluates **Saccade** side-by-side against **XGBoost**, **TabPFN v2**, **TabICL**, and **AutoGluon**.

## Setup

```bash
uv sync --extra benchmark
# Add --extra llm if running multimodal text datasets (womens_reviews, wine_points)
uv sync --extra llm --extra benchmark
```

## Available Datasets

| Name | Task | Type | Source |
| --- | --- | --- | --- |
| `german_credit` | Binary classification | Tabular | OpenML (`credit-g`) |
| `adult_income` | Binary classification | Tabular | OpenML (`adult`) |
| `womens_reviews` | 5-class classification | Multimodal (tabular + text) | Hugging Face (`saattrupdan/womens-clothing-ecommerce-reviews`) |
| `california_housing` | Regression | Tabular | scikit-learn (`fetch_california_housing`) |
| `ames_housing` | Regression | Tabular | OpenML (`house_prices`) |
| `wine_points` | Regression | Multimodal (tabular + text) | Hugging Face (`spawn99/wine-reviews`) |

## Usage

Run all 5 models across all 6 datasets:

```bash
uv run python -m benchmarks.run_benchmarks \
  --datasets german_credit adult_income womens_reviews california_housing ames_housing wine_points \
  --models saccade xgboost tabpfn tabicl autogluon \
  --preset balanced \
  --max-rows 3000 \
  --ag-time-limit 60 \
  --output results.json
```

Run a quick tabular subset on CPU:

```bash
CUDA_VISIBLE_DEVICES="" uv run python -m benchmarks.run_benchmarks \
  --datasets german_credit california_housing \
  --models saccade xgboost tabpfn tabicl \
  --preset fast
```
