"""On-demand public dataset loaders for Saccade multi-model benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.model_selection import train_test_split


@dataclass
class BenchmarkDataset:
    """Container for a train/test benchmark split."""

    name: str
    task: Literal["classification", "regression"]
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    num_cols: list[str] | None = None
    cat_cols: list[str] | None = None
    text_cols: list[str] | None = None


def load_benchmark_dataset(
    name: str,
    *,
    max_rows: int = 3000,
    test_size: float = 0.15,
    random_state: int = 42,
) -> BenchmarkDataset:
    """Download and split a public benchmark dataset on demand."""
    num_cols: list[str] | None = None
    cat_cols: list[str] | None = None
    text_cols: list[str] | None = None

    if name == "german_credit":
        bunch = fetch_openml(name="credit-g", version=1, as_frame=True)
        X = bunch.data.copy()
        y = (bunch.target.astype(str) == "good").astype(np.int64).to_numpy()
        task: Literal["classification", "regression"] = "classification"
    elif name == "adult_income":
        bunch = fetch_openml(name="adult", version=2, as_frame=True)
        X = bunch.data.copy()
        y = (bunch.target.astype(str).str.contains(">50K")).astype(np.int64).to_numpy()
        task = "classification"
    elif name == "womens_reviews":
        from datasets import load_dataset

        ds = load_dataset("saattrupdan/womens-clothing-ecommerce-reviews", split="train")
        raw = ds.to_pandas()
        col_map = {c.lower().replace(" ", "_"): c for c in raw.columns}
        rating_col = col_map.get("rating", "Rating")
        review_col = col_map.get("review_text", "Review Text")
        age_col = col_map.get("age", "Age")
        pos_col = col_map.get("positive_feedback_count", "Positive Feedback Count")
        div_col = col_map.get("division_name", "Division Name")
        dep_col = col_map.get("department_name", "Department Name")
        cls_col = col_map.get("class_name", "Class Name")
        raw = raw.dropna(subset=[rating_col, review_col]).reset_index(drop=True)
        X = pd.DataFrame(
            {
                "age": pd.to_numeric(raw[age_col], errors="coerce"),
                "positive_feedback_count": pd.to_numeric(raw[pos_col], errors="coerce"),
                "division_name": raw[div_col].astype(str),
                "department_name": raw[dep_col].astype(str),
                "class_name": raw[cls_col].astype(str),
                "review_text": raw[review_col].astype(str),
            }
        )
        y = (pd.to_numeric(raw[rating_col], errors="coerce").astype(np.int64).to_numpy() - 1)
        num_cols = ["age", "positive_feedback_count"]
        cat_cols = ["division_name", "department_name", "class_name"]
        text_cols = ["review_text"]
        task = "classification"
    elif name == "california_housing":
        bunch = fetch_california_housing(as_frame=True)
        X = bunch.data.copy()
        y = bunch.target.to_numpy(dtype=np.float64)
        task = "regression"
    elif name == "ames_housing":
        bunch = fetch_openml(name="house_prices", as_frame=True)
        X = bunch.data.drop(columns=["Id"], errors="ignore").copy()
        y = bunch.target.to_numpy(dtype=np.float64)
        task = "regression"
    elif name == "wine_points":
        from datasets import load_dataset

        ds = load_dataset("spawn99/wine-reviews", split="train")
        raw = ds.to_pandas()
        raw = raw.dropna(subset=["points", "description"]).reset_index(drop=True)
        X = pd.DataFrame(
            {
                "price": pd.to_numeric(raw["price"], errors="coerce"),
                "country": raw["country"].astype(str),
                "province": raw["province"].astype(str),
                "region_1": raw["region_1"].astype(str),
                "variety": raw["variety"].astype(str),
                "winery": raw["winery"].astype(str),
                "taster_name": raw["taster_name"].astype(str),
                "description": raw["description"].astype(str),
            }
        )
        y = pd.to_numeric(raw["points"], errors="coerce").to_numpy(dtype=np.float64)
        num_cols = ["price"]
        cat_cols = ["country", "province", "region_1", "variety", "winery", "taster_name"]
        text_cols = ["description"]
        task = "regression"
    else:
        raise ValueError(
            f"Unknown dataset {name!r}. Supported: german_credit, adult_income, "
            "womens_reviews, california_housing, ames_housing, wine_points."
        )

    if len(X) > max_rows:
        if task == "classification":
            X, _, y, _ = train_test_split(
                X, y, train_size=max_rows, stratify=y, random_state=random_state
            )
            X = X.reset_index(drop=True)
        else:
            rng = np.random.default_rng(random_state)
            idx = rng.choice(len(X), size=max_rows, replace=False)
            X = X.iloc[idx].reset_index(drop=True)
            y = y[idx]
    else:
        X = X.reset_index(drop=True)

    stratify = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    return BenchmarkDataset(
        name=name,
        task=task,
        X_train=X_train.reset_index(drop=True),
        y_train=y_train,
        X_test=X_test.reset_index(drop=True),
        y_test=y_test,
        num_cols=num_cols,
        cat_cols=cat_cols,
        text_cols=text_cols,
    )
