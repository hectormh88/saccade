"""Dataset-adaptive hyperparameter heuristics and micro-portfolio planning for Saccade.

This module powers Saccade's smart auto mode via :func:`resolve_auto_plan`:

1. **Zero-cost dataset-adaptive heuristics**: Automatically scales network width,
   depth, dropout, neighbor count, PLE binning, and interaction features to the
   dataset's ``(n_rows, n_num, n_cat, n_text, n_classes)`` profile whenever a
   hyperparameter is left at ``None`` or ``"auto"``.
2. **Micro-portfolio simplex selection**: Depending on ``preset`` (``"fast"``,
   ``"balanced"``, or ``"best"``), constructs a compact portfolio of complementary
   neural variants (e.g., base vs. higher-regularization / interaction-augmented)
   whose out-of-fold simplex weights automatically keep what helps and zero out
   what does not.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

PresetType = Literal["fast", "balanced", "best"]


@dataclass
class AutoPlan:
    """Resolved dataset-adaptive hyperparameters and expert portfolio."""

    preset: PresetType
    size_bucket: Literal["small", "medium", "large"]
    n_folds: int
    tabm_k: int
    tabm_d_block: int
    tabm_n_blocks: int
    tabm_dropout: float
    tabr_d_main: int
    tabr_k_neighbors: int
    tabr_dropout: float
    ple_n_bins: int
    gp_steps: int
    enable_interactions: bool
    use_gp_experts: bool
    tabm_specs: list[dict[str, Any]]
    tabr_specs: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the plan."""
        return asdict(self)


def resolve_auto_plan(
    n_rows: int,
    n_num: int,
    n_cat: int,
    n_text: int,
    n_classes: int = 0,
    *,
    task: Literal["classification", "regression"] = "classification",
    preset: PresetType = "balanced",
    gp_max_rows: int = 4000,
    n_folds: int | None = None,
    tabm_k: int | None = None,
    tabm_d_block: int | None = None,
    tabm_n_blocks: int | None = None,
    tabm_dropout: float | None = None,
    tabr_d_main: int | None = None,
    tabr_k_neighbors: int | None = None,
    tabr_dropout: float | None = None,
    ple_n_bins: int | None = None,
    gp_steps: int | None = None,
    enable_interactions: bool | Literal["auto"] = "auto",
) -> AutoPlan:
    """Resolve dataset-adaptive hyperparameters and micro-portfolio specs.

    Any explicitly provided hyperparameter (non-``None`` / non-``"auto"``)
    takes precedence over the dataset heuristic.
    """
    if preset not in ("fast", "balanced", "best"):
        raise ValueError(f"Unknown preset {preset!r}. Expected 'fast', 'balanced', or 'best'.")

    if n_rows < 1000:
        bucket: Literal["small", "medium", "large"] = "small"
        h_tabm_d = 128
        h_tabm_blocks = 2
        h_tabm_drop = 0.25
        h_tabr_d = 128
        h_tabr_k = min(32, max(8, n_rows // 15))
        h_tabr_drop = 0.25
        h_ple_bins = 16
    elif n_rows <= 5000:
        bucket = "medium"
        h_tabm_d = 256
        h_tabm_blocks = 3
        h_tabm_drop = 0.15
        h_tabr_d = 192
        h_tabr_k = 32
        h_tabr_drop = 0.20
        h_ple_bins = 24
    else:
        bucket = "large"
        h_tabm_d = 384
        h_tabm_blocks = 3
        h_tabm_drop = 0.10
        h_tabr_d = 256
        h_tabr_k = 48
        h_tabr_drop = 0.15
        h_ple_bins = 32

    r_folds = n_folds if n_folds is not None else (3 if preset == "fast" else 5)
    r_folds = max(2, min(r_folds, max(2, n_rows // 10)))
    r_tabm_k = tabm_k if tabm_k is not None else (8 if preset == "fast" else 16)
    r_tabm_d = tabm_d_block if tabm_d_block is not None else h_tabm_d
    r_tabm_blocks = tabm_n_blocks if tabm_n_blocks is not None else h_tabm_blocks
    r_tabm_drop = tabm_dropout if tabm_dropout is not None else h_tabm_drop
    r_tabr_d = tabr_d_main if tabr_d_main is not None else h_tabr_d
    r_tabr_k = tabr_k_neighbors if tabr_k_neighbors is not None else h_tabr_k
    r_tabr_k = max(4, min(r_tabr_k, max(4, n_rows // 3)))
    r_tabr_drop = tabr_dropout if tabr_dropout is not None else h_tabr_drop
    r_ple_bins = ple_n_bins if ple_n_bins is not None else h_ple_bins
    r_gp_steps = gp_steps if gp_steps is not None else (120 if preset == "fast" else 220)

    if enable_interactions == "auto":
        r_inter = (2 <= n_num <= 20) and (preset in ("balanced", "best")) and (bucket != "large" or preset == "best")
    else:
        r_inter = bool(enable_interactions) and (n_num >= 2)

    gp_limit = min(gp_max_rows, 2000) if preset == "fast" else gp_max_rows
    use_gp = n_rows <= gp_limit

    # Build micro-portfolio of complementary TabM & TabR variants
    tabm_specs: list[dict[str, Any]] = [
        {
            "name": "tabm",
            "d_model": r_tabm_d,
            "n_blocks": r_tabm_blocks,
            "k": r_tabm_k,
            "dropout": r_tabm_drop,
            "use_interactions": False,
            "seed_offset": 0,
        }
    ]
    tabr_specs: list[dict[str, Any]] = [
        {
            "name": "tabr",
            "d_main": r_tabr_d,
            "top_k": r_tabr_k,
            "dropout": r_tabr_drop,
            "use_interactions": False,
            "seed_offset": 7,
        }
    ]

    if preset == "balanced":
        tabm_specs.append(
            {
                "name": "tabm_alt",
                "d_model": max(64, r_tabm_d // 2) if bucket == "small" else r_tabm_d,
                "n_blocks": r_tabm_blocks,
                "k": r_tabm_k,
                "dropout": min(0.35, r_tabm_drop + 0.10),
                "use_interactions": r_inter,
                "seed_offset": 31,
            }
        )
    elif preset == "best":
        tabm_specs.append(
            {
                "name": "tabm_reg",
                "d_model": max(64, r_tabm_d // 2) if bucket == "small" else r_tabm_d,
                "n_blocks": max(2, r_tabm_blocks - 1),
                "k": r_tabm_k,
                "dropout": min(0.35, r_tabm_drop + 0.10),
                "use_interactions": False,
                "seed_offset": 31,
            }
        )
        tabm_specs.append(
            {
                "name": "tabm_inter" if r_inter else "tabm_wide",
                "d_model": min(512, int(r_tabm_d * 1.5)),
                "n_blocks": r_tabm_blocks,
                "k": r_tabm_k,
                "dropout": r_tabm_drop,
                "use_interactions": r_inter,
                "seed_offset": 67,
            }
        )
        tabr_specs.append(
            {
                "name": "tabr_alt",
                "d_main": r_tabr_d,
                "top_k": max(4, min(r_tabr_k * 2, max(4, n_rows // 3))),
                "dropout": min(0.35, r_tabr_drop + 0.05),
                "use_interactions": r_inter,
                "seed_offset": 43,
            }
        )

    return AutoPlan(
        preset=preset,
        size_bucket=bucket,
        n_folds=r_folds,
        tabm_k=r_tabm_k,
        tabm_d_block=r_tabm_d,
        tabm_n_blocks=r_tabm_blocks,
        tabm_dropout=r_tabm_drop,
        tabr_d_main=r_tabr_d,
        tabr_k_neighbors=r_tabr_k,
        tabr_dropout=r_tabr_drop,
        ple_n_bins=r_ple_bins,
        gp_steps=r_gp_steps,
        enable_interactions=r_inter,
        use_gp_experts=use_gp,
        tabm_specs=tabm_specs,
        tabr_specs=tabr_specs,
    )
