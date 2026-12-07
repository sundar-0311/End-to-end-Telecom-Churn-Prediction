"""Class-imbalance helpers.

Default strategy: class weighting inside the model (no synthetic rows, no leakage risk).
If SMOTE is tried later, apply it ONLY to training folds via imblearn.pipeline.Pipeline,
never before the split and never to val/test.
"""

from __future__ import annotations

import pandas as pd


def balanced_class_weights(y: pd.Series) -> dict[int, float]:
    counts = y.value_counts()
    total = len(y)
    return {int(cls): total / (len(counts) * n) for cls, n in counts.items()}


def scale_pos_weight(y: pd.Series) -> float:
    """negatives / positives, for XGBoost and LightGBM."""
    positives = int((y == 1).sum())
    if positives == 0:
        raise ValueError("No positive samples in y")
    return float((y == 0).sum() / positives)
