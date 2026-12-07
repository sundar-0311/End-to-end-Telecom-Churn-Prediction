import numpy as np
import pandas as pd

from churn.config import SplitCfg
from churn.data.clean import clean
from churn.data.split import split_data
from churn.features.engineer import add_features
from churn.features.imbalance import balanced_class_weights, scale_pos_weight
from churn.features.pipeline import build_preprocessor
from churn.schema import ENGINEERED, ID_COL, NUMERIC_BASE, TARGET

CFG = SplitCfg(prod_holdout_frac=0.30, test_frac=0.20, val_frac=0.20)


def _splits(raw_df: pd.DataFrame):
    return split_data(clean(raw_df), CFG, seed=42)


def test_add_features_handles_zero_tenure(raw_df: pd.DataFrame) -> None:
    out = add_features(clean(raw_df))
    new = out[out["tenure"] == 0]
    assert (new["avg_monthly_charge"] == new["MonthlyCharges"]).all()
    assert (new["charge_delta"] == 0).all()
    assert np.isfinite(out[ENGINEERED].to_numpy(dtype=float)).all()


def test_preprocessor_output_has_no_nans_and_no_id(raw_df: pd.DataFrame) -> None:
    s = _splits(raw_df)
    pre = build_preprocessor()
    X = pre.fit_transform(s.train.drop(columns=[TARGET]))
    assert not X.isna().any().any()
    assert ID_COL not in X.columns and TARGET not in X.columns


def test_val_and_test_have_same_columns_as_train(raw_df: pd.DataFrame) -> None:
    s = _splits(raw_df)
    pre = build_preprocessor()
    X_train = pre.fit_transform(s.train.drop(columns=[TARGET]))
    for part in (s.val, s.test):
        assert list(pre.transform(part.drop(columns=[TARGET])).columns) == list(X_train.columns)


def test_scaler_is_fit_on_train_only(raw_df: pd.DataFrame) -> None:
    """Leakage guard: the learned means must equal train means, not full-data means."""
    s = _splits(raw_df)
    pre = build_preprocessor()
    pre.fit(s.train.drop(columns=[TARGET]))
    learned = pre.named_steps["encode"].named_transformers_["num"].mean_
    expected = add_features(s.train)[[*NUMERIC_BASE, *ENGINEERED]].mean().to_numpy(dtype=float)
    assert np.allclose(learned, expected)
    full = add_features(clean(raw_df))[[*NUMERIC_BASE, *ENGINEERED]].mean().to_numpy(dtype=float)
    assert not np.allclose(learned, full)


def test_unseen_category_does_not_crash(raw_df: pd.DataFrame) -> None:
    s = _splits(raw_df)
    pre = build_preprocessor()
    pre.fit(s.train.drop(columns=[TARGET]))
    odd = s.val.drop(columns=[TARGET]).copy()
    odd["PaymentMethod"] = "Bitcoin"
    X = pre.transform(odd)
    pay_cols = [c for c in X.columns if c.startswith("PaymentMethod_")]
    assert (X[pay_cols].sum(axis=1) == 0).all()


def test_imbalance_helpers() -> None:
    y = pd.Series([0] * 75 + [1] * 25)
    assert scale_pos_weight(y) == 3.0
    w = balanced_class_weights(y)
    assert w[1] > w[0]
