"""MLflow helper shared by every DVC stage script."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import mlflow

from churn.config import ROOT, Params


def default_tracking_uri() -> str:
    # SQLite store: works locally and supports the Model Registry (Phase 8).
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")


@contextmanager
def mlflow_run(params: Params, run_name: str) -> Iterator[mlflow.ActiveRun]:
    mlflow.set_tracking_uri(default_tracking_uri())
    mlflow.set_experiment(params.mlflow.experiment)
    with mlflow.start_run(run_name=run_name) as run:
        yield run
