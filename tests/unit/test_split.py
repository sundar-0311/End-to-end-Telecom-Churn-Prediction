import pandas as pd

from churn.config import SplitCfg
from churn.data.clean import clean
from churn.data.split import split_data
from churn.schema import ID_COL, TARGET

CFG = SplitCfg(prod_holdout_frac=0.30, test_frac=0.20, val_frac=0.20)


def test_splits_are_disjoint_and_complete(raw_df: pd.DataFrame) -> None:
    df = clean(raw_df)
    s = split_data(df, CFG, seed=42)
    ids = [set(p[ID_COL]) for p in s.as_dict().values()]
    assert sum(len(i) for i in ids) == len(df)
    assert set().union(*ids) == set(df[ID_COL])  # nothing lost, nothing shared


def test_sizes_follow_config(raw_df: pd.DataFrame) -> None:
    df = clean(raw_df)
    s = split_data(df, CFG, seed=42)
    n = len(df)
    assert abs(len(s.prod_holdout) - 0.30 * n) <= 1
    dev = n - len(s.prod_holdout)
    assert abs(len(s.test) - 0.20 * dev) <= 1
    assert abs(len(s.val) - 0.20 * dev) <= 1


def test_churn_rate_is_stratified(raw_df: pd.DataFrame) -> None:
    df = clean(raw_df)
    s = split_data(df, CFG, seed=42)
    overall = df[TARGET].mean()
    for part in s.as_dict().values():
        assert abs(part[TARGET].mean() - overall) < 0.03


def test_same_seed_is_reproducible(raw_df: pd.DataFrame) -> None:
    df = clean(raw_df)
    a = split_data(df, CFG, seed=42)
    b = split_data(df, CFG, seed=42)
    assert a.train[ID_COL].tolist() == b.train[ID_COL].tolist()
