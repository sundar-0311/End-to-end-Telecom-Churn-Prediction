"""Stratified splitting. The production holdout is cut FIRST, exactly as in the EDA notebook."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import SplitCfg
from churn.schema import TARGET


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    prod_holdout: pd.DataFrame

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {
            "train": self.train,
            "val": self.val,
            "test": self.test,
            "prod_holdout": self.prod_holdout,
        }


def split_data(df: pd.DataFrame, cfg: SplitCfg, seed: int) -> Splits:
    """prod_holdout (30%) -> test -> val -> train, all stratified on the target.

    Use cases: train fits models and the preprocessor; val tunes hyperparameters and picks
    the cost threshold; test is reported once; prod_holdout simulates live traffic/drift.
    """
    dev, prod = train_test_split(
        df, test_size=cfg.prod_holdout_frac, stratify=df[TARGET], random_state=seed
    )
    trainval, test = train_test_split(
        dev, test_size=cfg.test_frac, stratify=dev[TARGET], random_state=seed
    )
    train, val = train_test_split(
        trainval,
        test_size=cfg.val_frac / (1 - cfg.test_frac),
        stratify=trainval[TARGET],
        random_state=seed,
    )
    return Splits(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
        prod_holdout=prod.reset_index(drop=True),
    )
