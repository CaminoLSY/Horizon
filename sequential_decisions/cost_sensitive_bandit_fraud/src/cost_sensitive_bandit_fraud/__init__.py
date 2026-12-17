"""Scenario-aware model selection for fraud detection via cost-sensitive bandits."""

from .bandits import (
    MABModelSelector,
    compute_reward,
    extract_context,
    get_bayes_threshold,
)
from .config import load_config
from .experiment import RollingWindowExperiment, run_pipeline

__version__ = "0.1.0"

__all__ = [
    "MABModelSelector",
    "RollingWindowExperiment",
    "compute_reward",
    "extract_context",
    "get_bayes_threshold",
    "load_config",
    "run_pipeline",
]
