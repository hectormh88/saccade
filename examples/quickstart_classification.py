"""Quickstart example: tabular classification with SaccadeClassifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from saccade import SaccadeClassifier, compute_classification_metrics


def main() -> None:
    X, y = make_classification(
        n_samples=300,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        random_state=42,
    )
    df = pd.DataFrame(X, columns=[f"num_{i}" for i in range(10)])
    # Add a synthetic categorical column
    rng = np.random.default_rng(42)
    df["segment"] = rng.choice(["alpha", "beta", "gamma"], size=len(df))

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, stratify=y, random_state=42
    )

    clf = SaccadeClassifier(
        mode="tabular_only",
        n_folds=3,
        tabm_k=8,
        tabm_d_block=64,
        tabm_n_blocks=2,
        tabr_d_main=64,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_test)
    metrics = compute_classification_metrics(proba, y_test)
    print(
        "SaccadeClassifier test metrics:",
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()},
    )
    print("Learned blend weights:", {k: round(v, 3) for k, v in clf.blend_weights_.items()})
    print(f"Calibrated temperature: {clf.temperature_:.4f}")


if __name__ == "__main__":
    main()
