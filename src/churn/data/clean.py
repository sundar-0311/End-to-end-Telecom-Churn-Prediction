"""Stateless cleaning. Safe to run before the split: nothing here is learned from data."""

from __future__ import annotations

import pandas as pd

from churn.schema import COLS_WITH_NO_SERVICE_LABEL, NO_SERVICE_LABELS, TARGET


def _strip_strings(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    return df


def _fix_total_charges(df: pd.DataFrame) -> pd.Series:
    """Blank TotalCharges are expected only for brand-new customers (tenure == 0)."""
    numeric = pd.to_numeric(df["TotalCharges"], errors="coerce")
    unexpected = numeric.isna() & (df["tenure"] != 0)
    if unexpected.any():
        raise ValueError(
            f"{int(unexpected.sum())} rows have missing TotalCharges with tenure > 0; "
            "this is not the known data issue, so refusing to guess."
        )
    return numeric.fillna(0.0)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy. Row order is preserved so the split stays reproducible.

    Works on training data (has Churn) and on API / inference data (no Churn).
    customerID is kept: the dashboard needs it. It is excluded from features later.
    """
    out = df.copy()
    out.columns = out.columns.str.strip()
    out = _strip_strings(out)

    out["TotalCharges"] = _fix_total_charges(out)

    present = [c for c in COLS_WITH_NO_SERVICE_LABEL if c in out.columns]
    out[present] = out[present].replace(NO_SERVICE_LABELS)

    if TARGET in out.columns:
        mapped = out[TARGET].map({"Yes": 1, "No": 0})
        if mapped.isna().any():
            raise ValueError(f"Unexpected values in {TARGET}: {out[TARGET].unique()}")
        out[TARGET] = mapped.astype(int)

    return out
