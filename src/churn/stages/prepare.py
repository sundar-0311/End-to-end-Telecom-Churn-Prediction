"""DVC stage `prepare`: raw CSV -> cleaned, split parquet files."""

from __future__ import annotations

import mlflow
import pandas as pd

from churn.config import load_params
from churn.data.clean import clean
from churn.data.split import split_data
from churn.schema import TARGET
from churn.tracking import mlflow_run


def main() -> None:
    params = load_params()
    raw = pd.read_csv(params.path(params.data.raw_path))
    splits = split_data(clean(raw), params.split, params.seed)

    processed = params.path(params.data.processed_dir)
    simulated = params.path(params.data.simulated_dir)
    processed.mkdir(parents=True, exist_ok=True)
    simulated.mkdir(parents=True, exist_ok=True)

    splits.train.to_parquet(processed / "train.parquet", index=False)
    splits.val.to_parquet(processed / "val.parquet", index=False)
    splits.test.to_parquet(processed / "test.parquet", index=False)
    splits.prod_holdout.to_parquet(simulated / "prod_holdout.parquet", index=False)

    with mlflow_run(params, "prepare"):
        mlflow.log_params({"seed": params.seed, **params.split.model_dump()})
        for name, part in splits.as_dict().items():
            mlflow.log_metric(f"{name}_rows", len(part))
            mlflow.log_metric(f"{name}_churn_rate", float(part[TARGET].mean()))
            print(f"{name:13s} rows={len(part):5d} churn_rate={part[TARGET].mean():.3f}")


if __name__ == "__main__":
    main()
