import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn.config import SplitCfg
from churn.data.clean import clean
from churn.data.split import split_data
from churn.features.pipeline import build_preprocessor
from churn.models.metrics import evaluate_scores
from churn.schema import TARGET


def test_perfect_ranking_gives_auc_one() -> None:
    y = np.array([0, 0, 1, 1])
    m = evaluate_scores(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["roc_auc"] == 1.0
    assert m["recall"] == 1.0 and m["precision"] == 1.0


def test_threshold_changes_recall_not_auc() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.9])
    low = evaluate_scores(y, p, threshold=0.25)
    high = evaluate_scores(y, p, threshold=0.5)
    assert low["roc_auc"] == high["roc_auc"]
    assert low["recall"] > high["recall"]


def test_no_positive_predictions_does_not_crash() -> None:
    m = evaluate_scores(np.array([0, 1, 0, 1]), np.array([0.1, 0.2, 0.3, 0.4]))
    assert m["precision"] == 0.0 and m["recall"] == 0.0


def test_full_pipeline_matches_stepwise_scores(raw_df: pd.DataFrame) -> None:
    """Training/serving skew guard: preprocessor+model on raw rows == model on features."""
    s = split_data(clean(raw_df), SplitCfg(prod_holdout_frac=0.3, test_frac=0.2, val_frac=0.2), 42)
    pre = build_preprocessor()
    X_train = pre.fit_transform(s.train.drop(columns=[TARGET]))
    clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(X_train, s.train[TARGET])

    raw_val = s.val.drop(columns=[TARGET])
    stepwise = clf.predict_proba(pre.transform(raw_val))[:, 1]
    full = Pipeline([("pre", pre), ("clf", clf)]).predict_proba(raw_val)[:, 1]
    assert np.allclose(stepwise, full)
