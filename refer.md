# Project reference: Telecom Churn Prediction & Retention API

Personal quick-reference of everything built so far (Phases 0 to 3, plus DVC/S3 setup). Update it as each phase is completed.

> Placeholders: `YOUR-BUCKET` = your S3 bucket name (stored in `.dvc/config`). Never write AWS keys in this file.

---

## 1. Where we are

| Phase | What | Status |
|---|---|---|
| 0 | Overview, architecture, README | Done |
| 1 | Git, DVC, S3 remote | Done |
| 2 | EDA notebook (`notebook/1_eda.ipynb`) | Written; run it and fill in the insights cell |
| 3 | Cleaning, split, features as `src/` modules, DVC `prepare` + `featurize` stages, 17 tests | Done, pushed |
| 4 | Logistic Regression baseline + MLflow | Next |
| 5 | RF / XGBoost / LightGBM, Optuna, cost-based threshold | Not started |
| 6 | SHAP | Not started |
| 7 | Full DVC pipeline (train, evaluate), metrics | Not started |
| 8 | MLflow Model Registry + promotion | Not started |
| 9 | FastAPI + Docker | Not started |
| 10 | Streamlit dashboard | Not started |
| 11 | EC2, Docker Compose, Nginx | Not started |
| 12 | GitHub Actions CI/CD + retraining gate | Not started |
| 13 | Monitoring: Evidently, Prometheus, Grafana | Not started |
| 14 | Tests, README, demo video, resume bullets, interview Qs | Not started |

Git history: `af4fc1d` (initial, CSV committed by mistake) then `cb58905` (Phase 3 + DVC; CSV moved from Git to DVC).

---

## 2. Project in one paragraph

Predict each telecom customer's churn probability, explain the top 3 reasons (SHAP), and choose the decision threshold by **business cost** (offer = Rs 500, lost customer = Rs 5,000, both configurable), reporting Rs saved versus "target no one" and "target everyone". Serve it with FastAPI plus a Streamlit dashboard, version data with DVC (S3 remote), track experiments in MLflow, deploy with Docker/EC2, automate with GitHub Actions, and monitor with Evidently/Prometheus/Grafana.

Dataset: Kaggle `blastchar/telco-customer-churn` (7,043 rows, 21 columns, about 26.5% churn).
Optional second dataset: Orange Telecom churn (`churn-bigml-80` / `churn-bigml-20`).

---

## 3. Folder layout (current)

```
.
├── .dvc/                      # DVC config (committed). config.local would hold secrets (never commit)
├── .env.example               # template for env vars (real .env is gitignored)
├── .gitignore
├── README.md                  # public project README
├── refer.md                   # this file
├── dvc.yaml                   # pipeline: prepare -> featurize
├── dvc.lock                   # exact hashes of each stage run (commit this)
├── params.yaml                # seed, split fractions, costs, MLflow experiment
├── pyproject.toml             # makes `churn` installable, pytest/ruff config
├── requirements.txt           # (still from the old NLP project; replace later)
├── notebook/1_eda.ipynb
├── data/
│   ├── raw/WA_Fn-UseC_-Telco-Customer-Churn.csv(.dvc)   # CSV in S3, pointer in Git
│   ├── processed/             # train/val/test.parquet   (DVC output)
│   ├── simulated/             # prod_holdout.parquet     (DVC output)
│   └── features/              # transformed train/val/test (DVC output)
├── artifacts/preprocessor.joblib                         # fitted pipeline (DVC output)
├── src/churn/
│   ├── schema.py  config.py  tracking.py
│   ├── data/      clean.py  split.py
│   ├── features/  engineer.py  pipeline.py  imbalance.py
│   └── stages/    prepare.py  featurize.py
├── tests/         conftest.py  unit/test_clean.py  test_split.py  test_features.py
└── mlflow.db      # local MLflow store (gitignored)
```

---

## 4. Setup flow (what we did, in order)

### 4.1 Git
```powershell
git init
git branch -M main
git remote add origin https://github.com/sundar-0311/End-to-end-Telecom-Churn-Prediction.git
git push -u origin main
```
Create the GitHub repo **without** README / .gitignore / license so the first push does not conflict.

### 4.2 AWS S3 for DVC (free-tier, a few MB)

**Cost safety first:** AWS Billing -> Budgets -> Create budget -> Zero-spend (or Rs 100). Free tier: 5 GB S3 for 12 months. Our data is under 1 MB.

1. **Bucket:** S3 -> Create bucket. Globally unique name, region `ap-south-1` (Mumbai), **Block all public access = ON**.
2. **IAM user:** IAM -> Users -> Create user `dvc-churn` (no console access).
3. **Least-privilege policy** (replace `YOUR-BUCKET` twice), attach to the user:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
      "Resource": "arn:aws:s3:::YOUR-BUCKET"
    },
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
      "Resource": "arn:aws:s3:::YOUR-BUCKET/*"
    }
  ]
}
```
4. **Access key:** user -> Security credentials -> Create access key -> "Command Line Interface". Copy the key ID and secret somewhere private. Never paste them in chat or commit them. If leaked: IAM -> delete the key and create a new one.
5. **Install AWS CLI and store the keys outside the repo:**
```powershell
pip install awscli            # or: winget install Amazon.AWSCLI
aws configure --profile churn # key ID, secret, region ap-south-1, output json
```
6. **Test:**
```powershell
aws s3 ls s3://YOUR-BUCKET --profile churn
```
Empty output with no error = credentials, profile and policy are correct.

Alternative without the CLI (keys go to `.dvc/config.local`, auto-gitignored):
```powershell
dvc remote modify --local storage access_key_id <KEY>
dvc remote modify --local storage secret_access_key <SECRET>
```

### 4.3 DVC
```powershell
dvc init
dvc remote add -d storage s3://YOUR-BUCKET/dvcstore
dvc remote modify storage region ap-south-1
dvc remote modify storage profile churn

# put the Kaggle CSV in data\raw\, then move it from Git to DVC:
git rm --cached archive.zip data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
dvc add data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
dvc push
dvc status -c          # "Cache and remote 'storage' are in sync."
```

### 4.4 Dataset download
- Primary: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- CLI: `kaggle datasets download -d blastchar/telco-customer-churn -p data/raw --unzip` (needs `kaggle.json`, which must stay out of Git).

---

## 5. Daily workflow

```powershell
pip install -e .          # once, so `churn` imports work
pytest -q                 # 17 tests
dvc repro                 # runs only stages whose deps/params changed
dvc push                  # upload outputs to S3 (NOT automatic)
git add .                 # includes dvc.lock
git commit -m "..."
git push

mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # run from project root
```

**Who stores what**

| Item | Git | S3 (DVC) | MLflow DB |
|---|---|---|---|
| Code, `dvc.yaml`, `params.yaml`, `dvc.lock`, `.dvc` pointers | Yes | | |
| CSV, parquet splits, `preprocessor.joblib` | | Yes | |
| Run parameters and metrics | | | Yes |

`dvc repro` runs locally; `dvc push` uploads. Anyone can clone, `dvc pull`, and get the exact data for that commit.

To restore data on a new machine: `git clone ...`, create the env, `aws configure --profile churn`, `dvc pull`.

---

## 6. Config files

### params.yaml
```yaml
seed: 42

data:
  raw_path: data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
  processed_dir: data/processed
  simulated_dir: data/simulated
  features_dir: data/features
  artifacts_dir: artifacts

# prod_holdout is taken from the FULL data first (same as the EDA notebook).
# test_frac and val_frac are fractions of the remaining development data.
split:
  prod_holdout_frac: 0.30
  test_frac: 0.20
  val_frac: 0.20

# Overridable via env vars COST_OFFER, COST_CHURN, COST_SAVE_RATE
costs:
  offer: 500
  churn: 5000
  save_rate: 1.0

mlflow:
  experiment: churn
```

### dvc.yaml
```yaml
stages:
  prepare:
    cmd: python -m churn.stages.prepare
    deps:
      - data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
      - src/churn/stages/prepare.py
      - src/churn/data
      - src/churn/schema.py
    params:
      - seed
      - split
    outs:
      - data/processed
      - data/simulated

  featurize:
    cmd: python -m churn.stages.featurize
    deps:
      - data/processed
      - src/churn/stages/featurize.py
      - src/churn/features
      - src/churn/schema.py
    outs:
      - data/features
      - artifacts/preprocessor.joblib
```
A stage re-runs only if one of its `deps`, its `params` values, or its `cmd` changed. Results are hashed into `dvc.lock`.

### pyproject.toml
Makes the package installable (`pip install -e .`), sets `pythonpath = ["src"]` for pytest, and `line-length = 100` for ruff.

### .gitignore (key points)
Ignores `.env`, `kaggle.json`, `archive.zip`, `mlruns/`, `mlflow.db`, caches. It deliberately does **not** list `data/`, `artifacts/`, `*.joblib` or `models/`: DVC writes its own ignore entries, and a Git ignore on the same path makes `dvc repro` fail.

---

## 7. Source code and explanations

### 7.1 `src/churn/schema.py`: single source of truth for columns
```python
from __future__ import annotations

ID_COL = "customerID"
TARGET = "Churn"

NUMERIC_BASE: list[str] = ["tenure", "MonthlyCharges", "TotalCharges"]
ENGINEERED: list[str] = ["n_addons", "avg_monthly_charge", "charge_delta"]
BINARY_PASSTHROUGH: list[str] = ["SeniorCitizen"]

ADDON_COLS: list[str] = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

CATEGORICAL: list[str] = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", *ADDON_COLS, "Contract", "PaperlessBilling", "PaymentMethod",
]

# These labels repeat information already held in InternetService / PhoneService.
NO_SERVICE_LABELS: dict[str, str] = {
    "No internet service": "No",
    "No phone service": "No",
}
COLS_WITH_NO_SERVICE_LABEL: list[str] = [*ADDON_COLS, "MultipleLines"]

FEATURE_INPUT_COLS: list[str] = [*NUMERIC_BASE, *BINARY_PASSTHROUGH, *CATEGORICAL]
```
- No logic; every other module imports column names from here, so a rename happens in one place.
- `customerID` is kept through cleaning (the dashboard needs it) but is never a feature.
- `FEATURE_INPUT_COLS` is the list of raw columns a caller must supply; it becomes the API request schema in Phase 9.

### 7.2 `src/churn/config.py`: typed access to `params.yaml`
```python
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


class Params(BaseModel):
    seed: int
    data: DataCfg
    split: SplitCfg
    costs: CostCfg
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
```
- Pydantic validates `params.yaml` on load (fractions between 0 and 1, `save_rate` in (0, 1], etc.), so a typo fails immediately instead of mid-training.
- `ROOT` resolves paths from the file location, so scripts work from any working directory.
- Env vars `COST_OFFER`, `COST_CHURN`, `COST_SAVE_RATE` override the yaml costs. Note: DVC does not track env overrides.

### 7.3 `src/churn/tracking.py`: shared MLflow helper
```python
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
```
- Every stage script wraps its work in `with mlflow_run(params, "<stage>")`.
- SQLite (not the plain `mlruns` folder) because the Model Registry in Phase 8 needs a database backend.
- Set `MLFLOW_TRACKING_URI` to point at a remote server later without changing code.

### 7.4 `src/churn/data/clean.py`: stateless cleaning
```python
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
```
Explanation:
- **Stateless** (nothing learned from data), so it is safe before the split: no leakage.
- **TotalCharges** is text because 11 rows are blank. Blanks occur only where `tenure == 0` (new customers, not billed yet), so they become `0.0`. Any blank elsewhere raises an error: fail loudly instead of guessing.
- **"No internet service" / "No phone service"** are mapped to "No" (the info is already in `InternetService` / `PhoneService`).
- **Target** `Yes/No` becomes `1/0`; unknown values raise.
- Works without a `Churn` column, so the same function cleans API input later.
- Works on a copy; row order and `customerID` preserved.

### 7.5 `src/churn/data/split.py`: stratified 4-way split
```python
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
    """prod_holdout (30%) -> test -> val -> train, all stratified on the target."""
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
```

| Part | Share | Used for |
|---|---|---|
| prod_holdout | 30% (2,113 rows) | Simulating live traffic and drift; untouched until monitoring |
| test | 14% (986) | Final score, reported once |
| val | 14% (986) | Tuning and choosing the Rs-cost threshold |
| train | 42% (2,958) | Fitting the preprocessor and models |

- The holdout is cut **first**, with the same seed and fraction as the EDA notebook, so EDA never saw production rows.
- `val_frac / (1 - test_frac)`: val is meant as 20% of the dev data, but only 80% remains at that point, so 0.20 / 0.80 = 0.25 of what is left.
- `stratify` keeps churn at about 26.5% in every part; `random_state` makes the split reproducible; `reset_index` avoids misalignment bugs.

### 7.6 `src/churn/features/engineer.py`: row-wise features
```python
from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from churn.schema import ADDON_COLS


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    out["n_addons"] = (out[ADDON_COLS] == "Yes").sum(axis=1)

    tenure = out["tenure"].astype(float)
    # New customers (tenure 0) have no billing history: fall back to their current monthly charge.
    out["avg_monthly_charge"] = (out["TotalCharges"] / tenure.where(tenure > 0)).fillna(
        out["MonthlyCharges"]
    )
    # Positive = paying more now than their historical average (price increase / upsell).
    out["charge_delta"] = out["MonthlyCharges"] - out["avg_monthly_charge"]
    return out


class FeatureAdder(BaseEstimator, TransformerMixin):
    """Stateless sklearn wrapper so the step lives inside the Pipeline."""

    def fit(self, X: pd.DataFrame, y: object = None) -> FeatureAdder:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_features(X)
```
- `n_addons`: how many of the six add-on services a customer has.
- `avg_monthly_charge`: `TotalCharges / tenure` (falls back to MonthlyCharges when tenure is 0, avoiding divide-by-zero).
- `charge_delta`: current price minus historical average, a price-increase signal.
- Each feature uses only its own row, so there is no leakage. Wrapping it as a stateless transformer keeps it inside the Pipeline, so training and serving apply the same code.

### 7.7 `src/churn/features/pipeline.py`: the preprocessing pipeline
```python
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.features.engineer import FeatureAdder
from churn.schema import BINARY_PASSTHROUGH, CATEGORICAL, ENGINEERED, NUMERIC_BASE


def build_preprocessor() -> Pipeline:
    encode = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), [*NUMERIC_BASE, *ENGINEERED]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("bin", "passthrough", BINARY_PASSTHROUGH),
        ],
        remainder="drop",  # drops customerID and the target if present
        verbose_feature_names_out=False,
    )
    encode.set_output(transform="pandas")  # keeps column names for SHAP later
    return Pipeline([("engineer", FeatureAdder()), ("encode", encode)])
```
- Numeric columns are standardised, categoricals one-hot encoded (`handle_unknown="ignore"` so an unseen category at serving time becomes all zeros instead of crashing), `SeniorCitizen` passes through.
- `remainder="drop"` removes `customerID` and `Churn`.
- Output is a pandas DataFrame with readable column names (41 features), needed for SHAP.
- **Always fit on train only; only `.transform()` val/test/prod/API.**

### 7.8 `src/churn/features/imbalance.py`
```python
from __future__ import annotations

import pandas as pd


def balanced_class_weights(y: pd.Series) -> dict[int, float]:
    counts = y.value_counts()
    total = len(y)
    return {int(cls): total / (len(counts) * n) for cls, n in counts.items()}


def scale_pos_weight(y: pd.Series) -> float:
    """negatives / positives, for XGBoost and LightGBM."""
    positives = int((y == 1).sum())
    if positives == 0:
        raise ValueError("No positive samples in y")
    return float((y == 0).sum() / positives)
```
- Default strategy: **class weights inside the model**, with no synthetic rows and no leakage risk.
- If SMOTE is tried later, use it only inside `imblearn.pipeline.Pipeline` on training folds, never before the split and never on val/test.
- Class weighting distorts predicted probabilities; since the threshold is chosen empirically on val by cost, that is acceptable, but do not read raw probabilities as true risk.

### 7.9 `src/churn/stages/prepare.py`: DVC stage 1
```python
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
```
The stage script only wires reusable functions together: read, clean, split, write parquet, log to MLflow. Parquet keeps dtypes (CSV would not).

### 7.10 `src/churn/stages/featurize.py`: DVC stage 2
```python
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
```
- Fits the preprocessor on train, transforms val and test, saves feature tables and `preprocessor.joblib`.
- The saved preprocessor is what the API loads in Phase 9, so serving applies exactly the training transformation.
- Asserts guard against column mismatches and NaNs.

---

## 8. Tests (17, all passing)

| File | What it checks |
|---|---|
| `test_clean.py` | Blank TotalCharges becomes 0; blank with tenure > 0 raises; "No service" labels mapped; target is 0/1; customerID kept and rows preserved; works without target; input not mutated |
| `test_split.py` | Splits disjoint and complete; sizes follow config; churn rate stratified; same seed reproducible |
| `test_features.py` | Zero-tenure feature handling; no NaNs and no ID/target in output; val/test columns match train; **scaler fit on train only (leakage test)**; unseen category does not crash; imbalance helpers |

`tests/conftest.py` builds a synthetic frame with the same 21 columns and quirks as the Telco CSV, so tests need no real data.

Run: `pytest -q`

---

## 9. Verified results (from the first `dvc repro`)

```
train         rows= 2958 churn_rate=0.265
val           rows=  986 churn_rate=0.265
test          rows=  986 churn_rate=0.266
prod_holdout  rows= 2113 churn_rate=0.265
41 features; preprocessor saved
```

---

## 10. Concept notes

**DVC vs Git vs MLflow**
- Git: code and small text files, plus DVC pointer files and `dvc.lock`.
- DVC: large data and pipeline outputs, stored in S3, linked to a Git commit by hash.
- MLflow: experiment parameters, metrics, models, registry.

**Leakage checklist (used so far)**
1. Split before anything that learns from data.
2. Preprocessor fit on train only.
3. Production holdout cut first and never used in EDA.
4. Threshold and tuning use val; test is reported once.
5. Class balancing only on training data.
6. `customerID` is never a feature.

**Business-cost idea (from the EDA notebook):** an offer pays off when churn probability exceeds `offer / churn_cost = 500 / 5000 = 10%` (assuming the offer always works), so the cost-optimal threshold will be well below 0.5 and recall matters more than precision. `save_rate` in `params.yaml` lets Phase 5 model offers that do not always work.

---

## 11. Problems we hit and fixes

| Problem | Cause | Fix |
|---|---|---|
| Phase 1 commit contained the CSV and `archive.zip`, with no `.gitignore` or `.dvc/` | Commit made before DVC was set up | `git rm --cached ...`, `dvc add`, `dvc push`; old commit still holds the CSV (public data, left as is) |
| `aws : The term 'aws' is not recognized` | AWS CLI not installed | `pip install awscli` (or winget), then `aws configure --profile churn` |
| `aws s3 ls` prints nothing | Not an error: empty bucket | Success |
| DVC warnings "missing version info" before first repro | Stage outputs did not exist yet | Run `dvc repro` |
| MLflow UI looked empty | UI pointed at a different store, or the empty `Default` experiment was open | Start from project root with `--backend-store-uri sqlite:///mlflow.db`; open the `churn` experiment |
| `NativeCommandError` after `git push` in PowerShell | Git writes progress to stderr | Ignore; `main -> main` means success |
| `LF will be replaced by CRLF` warnings | Windows line endings | Harmless; `git config core.autocrlf true` silences them |

**Other common errors**
- `ModuleNotFoundError: churn` -> `pip install -e .`
- `is git-ignored` during `dvc repro` -> remove the Git ignore on that DVC output path
- `output ... already tracked by SCM` -> `git rm -r --cached <path>`
- `AccessDenied` on `dvc push` -> IAM policy bucket name wrong, or `/*` missing
- Region redirect error -> `dvc remote modify storage region <bucket region>`
- `sparse_output` unexpected argument -> `pip install -U scikit-learn`
- `ValueError ... TotalCharges with tenure > 0` -> wrong CSV version

---

## 12. Command cheat sheet

```powershell
# Git
git status
git add .
git commit -m "type: message"
git push

# DVC
dvc repro                 # run changed stages
dvc push                  # upload outputs to S3
dvc pull                  # download from S3
dvc status -c             # cache vs remote
dvc metrics show          # (after metrics are added)
dvc params diff

# Env / tests
pip install -e .
pytest -q
ruff check .

# MLflow (from project root)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# AWS
aws configure --profile churn
aws s3 ls s3://YOUR-BUCKET --profile churn
aws s3 ls s3://YOUR-BUCKET/dvcstore/ --recursive --profile churn
```

---

## 13. Next steps

1. Run `notebook/1_eda.ipynb` and fill in its insights cell (numbers for README and interviews).
2. **Phase 4:** Logistic Regression baseline (`class_weight="balanced"`) trained on `data/features/train.parquet`, evaluated on val; log ROC-AUC, recall, precision, PR-AUC and the model to MLflow; add a `train` stage and a metrics file to `dvc.yaml`.
3. Phase 5: RF / XGBoost / LightGBM, Optuna, cost-based threshold, Rs saved vs target-none and target-all.
4. Replace `requirements.txt` (still from the old NLP project) with the churn project's dependencies.
