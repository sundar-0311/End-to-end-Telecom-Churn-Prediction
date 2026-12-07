"""Typed access to params.yaml, with env-var overrides for the business costs."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]


class DataCfg(BaseModel):
    raw_path: str
    processed_dir: str
    simulated_dir: str
    features_dir: str
    artifacts_dir: str


class SplitCfg(BaseModel):
    prod_holdout_frac: float = Field(gt=0, lt=1)
    test_frac: float = Field(gt=0, lt=1)
    val_frac: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def _fractions_leave_room_for_train(self) -> SplitCfg:
        if self.test_frac + self.val_frac >= 1:
            raise ValueError("test_frac + val_frac must be < 1")
        return self


class CostCfg(BaseModel):
    offer: float = Field(ge=0)
    churn: float = Field(gt=0)
    save_rate: float = Field(gt=0, le=1)


class MlflowCfg(BaseModel):
    experiment: str = "churn"


class LogregCfg(BaseModel):
    C: float = Field(gt=0)
    max_iter: int = Field(gt=0)
    class_weight: str | None = None


class TrainCfg(BaseModel):
    logreg: LogregCfg


class Params(BaseModel):
    seed: int
    data: DataCfg
    split: SplitCfg
    costs: CostCfg
    train: TrainCfg
    mlflow: MlflowCfg = MlflowCfg()

    @staticmethod
    def path(relative: str) -> Path:
        return ROOT / relative


_COST_ENV = {"offer": "COST_OFFER", "churn": "COST_CHURN", "save_rate": "COST_SAVE_RATE"}


def load_params(path: Path | None = None) -> Params:
    file = path or ROOT / "params.yaml"
    raw = yaml.safe_load(file.read_text(encoding="utf-8"))
    costs = raw.setdefault("costs", {})
    for key, env_name in _COST_ENV.items():
        if env_name in os.environ:
            costs[key] = float(os.environ[env_name])
    return Params(**raw)
