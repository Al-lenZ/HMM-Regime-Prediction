"""
hmm_overlay
===========
Pre-trainable 3-state Gaussian HMM regime overlay for a momentum strategy.

Public API::

    from hmm_overlay import RegimeOverlay, compute_features, build_target_b

The overlay was trained against the Target B momentum-strength composite using
the four screened features (breadth_mean_13w, drawdown_26w,
realized_ic_mean_52w, bottom_turnover_top3_mean_13w).  See `model.py` for the
anti-look-ahead contract.
"""
from .features import FEATURE_COLUMNS, compute_features
from .model import ARTIFACT_VERSION, STATE_NAMES, FitMetadata, RegimeOverlay
from .targets import build_target_b

__all__ = [
    "ARTIFACT_VERSION",
    "FEATURE_COLUMNS",
    "FitMetadata",
    "RegimeOverlay",
    "STATE_NAMES",
    "build_target_b",
    "compute_features",
]
