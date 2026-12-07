"""DVC stage `featurize`: fit the preprocessor on TRAIN only, transform all splits."""

from __future__ import annotations

import joblib
import mlflow
import pandas as pd

from churn.config import load_params
from churn.schema import TARGET
from churn.features.pipeline import build_preprocessor
from churn.tracking import mlflow_run


def main() -> None:
    params = load_params()
    processed = params.path(params.data.processed_dir)
    features_dir = params.path(params.data.features_dir)
    artifacts = params.path(params.data.artifacts_dir)
    features_dir.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)

    frames = {n: pd.read_parquet(processed / f"{n}.parquet") for n in ("train", "val", "test")}

    pre = build_preprocessor()
    # LEAKAGE GUARD: fit on train only. val/test only ever go through .transform().
    X_train = pre.fit_transform(frames["train"].drop(columns=[TARGET]))
    transformed = {"train": X_train}
    for name in ("val", "test"):
        transformed[name] = pre.transform(frames[name].drop(columns=[TARGET]))

    for name, X in transformed.items():
        assert list(X.columns) == list(X_train.columns), "feature columns differ between splits"
        assert not X.isna().any().any(), f"NaNs in {name} features"
        out = X.reset_index(drop=True).assign(**{TARGET: frames[name][TARGET].to_numpy()})
        out.to_parquet(features_dir / f"{name}.parquet", index=False)

    joblib.dump(pre, artifacts / "preprocessor.joblib")

    with mlflow_run(params, "featurize"):
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_dict({"features": list(X_train.columns)}, "feature_names.json")
        print(f"{X_train.shape[1]} features; preprocessor saved to {artifacts}")


if __name__ == "__main__":
    main()
