"""Row-wise engineered features. Each uses only that row's own values, so there is no leakage."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from churn.schema import ADDON_COLS


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    out["n_addons"] = (out[ADDON_COLS] == "Yes").sum(axis=1)

    tenure = out["tenure"].astype(float)
    # New customers (tenure 0) have no billing history: fall back to their current monthly charge.
    out["avg_monthly_charge"] = (out["TotalCharges"] / tenure.where(tenure > 0)).fillna(
        out["MonthlyCharges"]
    )
    # Positive = paying more now than their historical average (price increase / upsell).
    out["charge_delta"] = out["MonthlyCharges"] - out["avg_monthly_charge"]
    return out


class FeatureAdder(BaseEstimator, TransformerMixin):
    """Stateless sklearn wrapper so the step lives inside the Pipeline."""

    def fit(self, X: pd.DataFrame, y: object = None) -> FeatureAdder:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_features(X)
