"""CLI benchmark runner: Saccade vs. XGBoost, TabPFN (v2), TabICL, and AutoGluon."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from benchmarks.baselines import (
    run_autogluon_classification,
    run_autogluon_regression,
    run_tabicl_classification,
    run_tabicl_regression,
    run_tabpfn_classification,
    run_tabpfn_regression,
    run_xgboost_classification,
    run_xgboost_regression,
)
from benchmarks.datasets import load_benchmark_dataset
from saccade import (
    SaccadeClassifier,
    SaccadeRegressor,
    compute_classification_metrics,
    compute_regression_metrics,
)

ALL_DATASETS = [
    "german_credit",
    "adult_income",
    "womens_reviews",
    "california_housing",
    "ames_housing",
    "wine_points",
]
ALL_MODELS = ["saccade", "xgboost", "tabpfn", "tabicl", "autogluon"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Saccade vs. XGBoost, TabPFN (v2), TabICL, and AutoGluon."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["german_credit", "california_housing"],
        choices=ALL_DATASETS,
        help="Public datasets to evaluate.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=ALL_MODELS,
        choices=ALL_MODELS,
        help="Models to compare.",
    )
    parser.add_argument("--max-rows", type=int, default=3000, help="Maximum rows per dataset.")
    parser.add_argument(
        "--preset",
        default="balanced",
        choices=["fast", "balanced", "best"],
        help="Saccade auto-mode preset.",
    )
    parser.add_argument(
        "--saccade-text-mode",
        default="auto",
        choices=["auto", "frozen", "lora_text"],
        help="Saccade mode for multimodal text datasets.",
    )
    parser.add_argument(
        "--ag-time-limit",
        type=int,
        default=60,
        help="AutoGluon time limit in seconds per task.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    return parser.parse_args()


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    report: dict[str, Any] = {}

    for name in args.datasets:
        ds = load_benchmark_dataset(name, max_rows=args.max_rows, random_state=args.seed)
        print(
            f"\n=== {name} ({ds.task}, train={len(ds.X_train)}, test={len(ds.X_test)}) ===",
            flush=True,
        )
        ds_res: dict[str, Any] = {"task": ds.task, "n_train": len(ds.X_train), "n_test": len(ds.X_test)}

        for model_name in args.models:
            t0 = time.perf_counter()
            if ds.task == "classification":
                if model_name == "saccade":
                    mode = args.saccade_text_mode if ds.text_cols else "tabular_only"
                    est = SaccadeClassifier(
                        mode=mode,
                        preset=args.preset,
                        llm_epochs=3,
                        llm_max_tokens=256,
                        llm_fp8=(mode == "frozen"),
                        random_state=args.seed,
                    )
                    est.fit(
                        ds.X_train,
                        ds.y_train,
                        num_cols=ds.num_cols,
                        cat_cols=ds.cat_cols,
                        text_cols=ds.text_cols,
                    )
                    proba = est.predict_proba(ds.X_test)
                    metrics = compute_classification_metrics(proba, ds.y_test)
                    del est
                elif model_name == "xgboost":
                    metrics = run_xgboost_classification(
                        ds.X_train, ds.y_train, ds.X_test, ds.y_test,
                        num_cols=ds.num_cols, cat_cols=ds.cat_cols, text_cols=ds.text_cols,
                        random_state=args.seed,
                    )
                elif model_name == "tabpfn":
                    metrics = run_tabpfn_classification(
                        ds.X_train, ds.y_train, ds.X_test, ds.y_test,
                        num_cols=ds.num_cols, cat_cols=ds.cat_cols, text_cols=ds.text_cols,
                        random_state=args.seed,
                    )
                elif model_name == "tabicl":
                    metrics = run_tabicl_classification(
                        ds.X_train, ds.y_train, ds.X_test, ds.y_test,
                        num_cols=ds.num_cols, cat_cols=ds.cat_cols, text_cols=ds.text_cols,
                        random_state=args.seed,
                    )
                elif model_name == "autogluon":
                    metrics = run_autogluon_classification(
                        ds.X_train, ds.y_train, ds.X_test, ds.y_test,
                        time_limit=args.ag_time_limit, random_state=args.seed,
                    )
                else:
                    continue
                dt = time.perf_counter() - t0
                metrics["time_s"] = round(dt, 1)
                print(
                    f"  {model_name:10s}: acc={metrics['accuracy']:.4f}  "
                    f"auc={metrics['roc_auc']:.4f}  nll={metrics['nll']:.4f}  ({dt:.1f}s)",
                    flush=True,
                )
            else:
                if model_name == "saccade":
                    mode = args.saccade_text_mode if ds.text_cols else "tabular_only"
                    reg = SaccadeRegressor(
                        mode=mode,
                        preset=args.preset,
                        llm_epochs=3,
                        llm_max_tokens=256,
                        llm_fp8=(mode == "frozen"),
                        random_state=args.seed,
                    )
                    reg.fit(
                        ds.X_train,
                        ds.y_train,
                        num_cols=ds.num_cols,
                        cat_cols=ds.cat_cols,
                        text_cols=ds.text_cols,
                    )
                    y_pred = reg.predict(ds.X_test)
                    q = reg.predict_quantiles(ds.X_test)
                    q_mat = np.column_stack([q[k] for k in ("q05", "q25", "q50", "q75", "q95")])
                    metrics = compute_regression_metrics(ds.y_test, y_pred, q_mat)
                    del reg
                elif model_name == "xgboost":
                    metrics = run_xgboost_regression(
                        ds.X_train, ds.y_train, ds.X_test, ds.y_test,
                        num_cols=ds.num_cols, cat_cols=ds.cat_cols, text_cols=ds.text_cols,
                        random_state=args.seed,
                    )
                elif model_name == "tabpfn":
                    metrics = run_tabpfn_regression(
                        ds.X_train, ds.y_train, ds.X_test, ds.y_test,
                        num_cols=ds.num_cols, cat_cols=ds.cat_cols, text_cols=ds.text_cols,
                        random_state=args.seed,
                    )
                elif model_name == "tabicl":
                    metrics = run_tabicl_regression(
                        ds.X_train, ds.y_train, ds.X_test, ds.y_test,
                        num_cols=ds.num_cols, cat_cols=ds.cat_cols, text_cols=ds.text_cols,
                        random_state=args.seed,
                    )
                elif model_name == "autogluon":
                    metrics = run_autogluon_regression(
                        ds.X_train, ds.y_train, ds.X_test, ds.y_test,
                        time_limit=args.ag_time_limit, random_state=args.seed,
                    )
                else:
                    continue
                dt = time.perf_counter() - t0
                metrics["time_s"] = round(dt, 1)
                print(
                    f"  {model_name:10s}: rmse={metrics['rmse']:.4f}  r2={metrics['r2']:.4f}  "
                    f"winkler_90={metrics['winkler_90']:.4f}  ({dt:.1f}s)",
                    flush=True,
                )

            ds_res[model_name] = {k: (None if v is None else float(v)) for k, v in metrics.items()}
            _cleanup()

        report[name] = ds_res
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.output is not None:
        print(f"\nSaved benchmark report to {args.output}")


if __name__ == "__main__":
    main()
