"""Saccade: Pure-neural tabular and multimodal machine learning library."""

from saccade.auto import AutoPlan, PresetType, resolve_auto_plan
from saccade.estimator import SaccadeClassifier, SaccadeHintWarning, SaccadeRegressor
from saccade.hardware import HardwareProfile, detect_hardware_profile
from saccade.metrics import (
    compute_classification_metrics,
    compute_regression_metrics,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AutoPlan",
    "PresetType",
    "SaccadeClassifier",
    "SaccadeHintWarning",
    "SaccadeRegressor",
    "HardwareProfile",
    "detect_hardware_profile",
    "resolve_auto_plan",
    "compute_classification_metrics",
    "compute_regression_metrics",
]
