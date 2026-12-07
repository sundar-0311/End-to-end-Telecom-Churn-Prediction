"""DVC stage `train_baseline`: Logistic Regression, evaluated on VALIDATION (test stays untouched)."""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay
from sklearn.pipeline import Pipeline

from churn.config import load_params
from churn.models.metrics import evaluate_scores
from churn.schema import TARGET
from churn.tracking import mlflow_run


def main() -> None:
    params = load_params()
    features = params.path(params.data.features_dir)
    processed = params.path(params.data.processed_dir)
    artifacts = params.path(params.data.artifacts_dir)
    reports = params.path("reports")
    reports.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(features / "train.parquet")
    val = pd.read_parquet(features / "val.parquet")
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_val, y_val = val.drop(columns=[TARGET]), val[TARGET]

    cfg = params.train.logreg
    clf = LogisticRegression(**cfg.model_dump(), random_state=params.seed)
    clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_val)[:, 1]
    metrics = evaluate_scores(y_val.to_numpy(), proba)

    # Serving model = fitted preprocessor + fitted classifier, taking CLEANED raw columns.
    pre = joblib.load(artifacts / "preprocessor.joblib")
    full = Pipeline([("pre", pre), ("clf", clf)])
    raw_val = pd.read_parquet(processed / "val.parquet").drop(columns=[TARGET])
    # Training/serving skew guard: the full pipeline must reproduce the training-time scores.
    assert np.allclose(full.predict_proba(raw_val)[:, 1], proba), "pipeline output differs"

    joblib.dump(full, artifacts / "baseline_pipeline.joblib")
    (reports / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    with mlflow_run(params, "baseline_logreg"):
        mlflow.set_tag("model_family", "logreg")
        mlflow.log_params({"seed": params.seed, **cfg.model_dump()})
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})

        fig, ax = plt.subplots()
        RocCurveDisplay.from_predictions(y_val, proba, ax=ax, name="LogReg (val)")
        mlflow.log_figure(fig, "roc_val.png")
        plt.close(fig)

        # Declare integer inputs as float64 so the logged schema tolerates missing values.
        example = raw_val.head(5)
        example = example.astype({c: "float64" for c in example.select_dtypes("integer").columns})
        # cloudpickle (not skops) because the pipeline holds our custom FeatureAdder class.
        mlflow.sklearn.log_model(
            full, name="model", input_example=example, serialization_format="cloudpickle"
        )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
