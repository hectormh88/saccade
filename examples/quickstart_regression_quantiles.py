"""Quickstart example: tabular regression with calibrated quantiles."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from saccade import SaccadeRegressor, compute_regression_metrics


def main() -> None:
    X, y = make_regression(
        n_samples=300,
        n_features=8,
        n_informative=6,
        noise=10.0,
        random_state=42,
    )
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(8)])
    rng = np.random.default_rng(42)
    df["region"] = rng.choice(["north", "south", "west"], size=len(df))

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=42
    )

    reg = SaccadeRegressor(
        mode="tabular_only",
        n_folds=3,
        target_transform="auto",
        conformal_method="cqr",
        tabm_k=8,
        tabm_d_block=64,
        tabm_n_blocks=2,
        tabr_d_main=64,
        gp_steps=60,
        random_state=42,
    )
    reg.fit(X_train, y_train)

    y_pred = reg.predict(X_test)
    quantiles = reg.predict_quantiles(X_test)
    q_mat = np.column_stack([quantiles[k] for k in ("q05", "q25", "q50", "q75", "q95")])
    metrics = compute_regression_metrics(y_test, y_pred, q_mat)
    print(
        "SaccadeRegressor test metrics:",
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()},
    )
    print("Learned blend weights:", {k: round(v, 3) for k, v in reg.blend_weights_.items()})
    print(
        f"Sample 0 prediction: {y_pred[0]:.2f} "
        f"(90% interval: [{quantiles['q05'][0]:.2f}, {quantiles['q95'][0]:.2f}])"
    )


if __name__ == "__main__":
    main()
