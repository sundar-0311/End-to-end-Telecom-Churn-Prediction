# Telecom Customer Churn Prediction & Retention API

End-to-end MLOps project: predicts each customer's churn probability, explains the top 3 reasons with SHAP, and picks the decision threshold by **business cost** (not accuracy). Served via FastAPI, versioned with DVC, tracked with MLflow, shipped by GitHub Actions to EC2, and monitored with Evidently + Prometheus + Grafana.

![CI](https://img.shields.io/badge/CI-GitHub_Actions-blue) ![Python](https://img.shields.io/badge/python-3.11-blue) ![License](https://img.shields.io/badge/license-MIT-green)

> **Status:** Phase 0 (design). Metrics marked `TBD` are filled in as phases complete. Do not publish numbers you have not measured.

---

## Table of contents

1. [Business problem](#business-problem)
2. [Key features](#key-features)
3. [Architecture](#architecture)
4. [Tech stack](#tech-stack)
5. [Dataset](#dataset)
6. [Results](#results)
7. [Repository structure](#repository-structure)
8. [Quick start](#quick-start)
9. [Reproducing the pipeline](#reproducing-the-pipeline)
10. [API reference](#api-reference)
11. [Cost-based thresholding](#cost-based-thresholding)
12. [Model registry & champion/challenger](#model-registry--championchallenger)
13. [CI/CD](#cicd)
14. [Monitoring & drift](#monitoring--drift)
15. [Deployment (EC2)](#deployment-ec2)
16. [Testing](#testing)
17. [Configuration & secrets](#configuration--secrets)
18. [Design decisions & leakage prevention](#design-decisions--leakage-prevention)
19. [Roadmap](#roadmap)
20. [License](#license)

---

## Business problem

Acquiring a new customer costs far more than retaining one, but retention offers are not free. Blindly targeting everyone wastes money; targeting no one loses customers. The goal is to flag *only* the customers worth an offer.

| Parameter | Default | Config key |
|---|---|---|
| Retention offer cost | ₹500 | `COST_OFFER` |
| Revenue lost per churned customer | ₹5,000 | `COST_CHURN` |

Both are configurable in `params.yaml` or via environment variables. The model reports expected savings versus two baselines: **target no one** and **target everyone**.

## Key features

- Churn probability per customer plus **top-3 SHAP reasons** in plain language
- **Cost-optimised threshold** with ₹ saved vs. both baselines
- FastAPI: `/predict`, `/predict_batch` (CSV), `/explain`, `/health`, `/metrics`
- Streamlit dashboard of at-risk customers with recommended actions
- DVC pipeline (`prepare → featurize → train → evaluate`) with S3 remote
- MLflow tracking (Logistic Regression, Random Forest, XGBoost, LightGBM) and Model Registry (Staging → Production)
- CI/CD: lint, tests, Docker build, deploy to EC2
- Retraining workflow with a **promotion gate**: challenger replaces Production only if it beats it on business cost *and* ROC-AUC
- Monitoring: Evidently drift reports, Prometheus + Grafana (latency, prediction distribution), logging of every prediction

## Architecture

```mermaid
flowchart LR
    subgraph Data
        K[Kaggle Telco CSV] --> D[DVC + S3 remote]
    end
    subgraph Training
        D --> P[prepare] --> F[featurize] --> T[train + Optuna]
        T --> E[evaluate + cost threshold]
        T -. logs .-> M[(MLflow Tracking)]
        E --> R[(Model Registry<br/>Staging / Production)]
    end
    subgraph Serving
        R --> API[FastAPI + SHAP]
        API --> UI[Streamlit dashboard]
        N[Nginx] --> API
        U[Client] --> N
    end
    subgraph Monitoring
        API --> L[(Prediction logs)]
        API --> PR[Prometheus] --> G[Grafana]
        L --> EV[Evidently drift report]
    end
    subgraph CICD[GitHub Actions]
        GH[Push / PR] --> CI[lint + test + docker build] --> DEP[Deploy to EC2]
        CRON[Scheduled retrain] --> CH{Challenger beats<br/>Production?}
        CH -- yes --> R
    end
    EV -. drift alert .-> CRON
```

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11 |
| ML | scikit-learn, XGBoost, LightGBM, Optuna, imbalanced-learn, SHAP |
| Data versioning | DVC (S3 remote) |
| Experiment tracking | MLflow (Tracking + Model Registry) |
| Serving | FastAPI, Pydantic, Uvicorn, Streamlit |
| Containers | Docker, Docker Compose, Nginx |
| CI/CD | GitHub Actions, Ruff, Black, pytest |
| Monitoring | Evidently, Prometheus, Grafana |
| Cloud | AWS S3, EC2 (free-tier) |

## Dataset

- **Primary:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 rows, 21 columns, ~26.5% churn.
- **Generalisation check (optional):** Orange Telecom churn (`churn-bigml-80` / `churn-bigml-20`).
- **Production simulation:** 30% of data is held back, never used in training. It is perturbed (e.g. higher `MonthlyCharges`, shifted `Contract` mix) and replayed in batches to trigger drift.

Raw data is **not** committed to Git. It is tracked by DVC.

## Results

| Model | ROC-AUC | Recall @ chosen threshold | Net ₹ saved (test set) |
|---|---|---|---|
| Logistic Regression (baseline) | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD |
| LightGBM | TBD | TBD | TBD |

| Strategy | Net ₹ on test set |
|---|---|
| Target no one | TBD |
| Target everyone | TBD |
| **Model @ cost-optimal threshold** | **TBD** |

Serving: p95 latency for `/predict` = **TBD ms** (measured with `locust` / `hey`, N = TBD requests).

## Repository structure

```
churn-mlops/
├── .github/workflows/
│   ├── ci.yml                 # lint, test, docker build
│   ├── deploy.yml             # deploy to EC2
│   └── retrain.yml            # champion/challenger retraining
├── configs/
│   └── params.yaml            # hyperparameters, costs, paths
├── data/                      # DVC-tracked, git-ignored
│   ├── raw/
│   ├── processed/
│   └── simulated/
├── deploy/
│   ├── docker-compose.yml
│   ├── nginx/nginx.conf
│   └── prometheus/prometheus.yml
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.dashboard
├── notebooks/                 # EDA only; no production logic
├── reports/                   # metrics.json, figures, drift reports
├── scripts/
│   ├── simulate_production.py
│   └── promote_model.py
├── src/churn/
│   ├── config.py              # typed settings (env + yaml)
│   ├── data/                  # load, clean, split
│   ├── features/              # sklearn transformers, pipeline
│   ├── models/                # train, tune, evaluate, threshold
│   ├── explain/               # SHAP helpers
│   ├── registry/              # MLflow registry + promotion logic
│   ├── api/                   # FastAPI app, schemas, routes
│   ├── monitoring/            # drift, metrics, prediction logger
│   └── dashboard/             # Streamlit app
├── tests/
│   ├── unit/
│   └── integration/
├── dvc.yaml
├── params.yaml
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Quick start

**Prerequisites:** Python 3.11, Git, Docker, an AWS account (free tier), a Kaggle API token.

```bash
git clone https://github.com/<your-username>/churn-mlops.git
cd churn-mlops

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                 # then fill in values (never commit .env)
```

Pull the data and run everything:

```bash
dvc pull                             # fetch versioned data from S3
dvc repro                            # prepare -> featurize -> train -> evaluate
mlflow ui --port 5000                # inspect experiments
```

Run the full stack locally:

```bash
docker compose -f deploy/docker-compose.yml up --build
```

| Service | URL |
|---|---|
| API docs | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

## Reproducing the pipeline

```yaml
# dvc.yaml (stages)
prepare:    clean data, fix TotalCharges blanks, stratified train/test/prod-holdout split
featurize:  fit encoders/scalers on TRAIN only, save pipeline artifact
train:      baseline + RF + XGB + LGBM, Optuna tuning, log to MLflow
evaluate:   cost-based threshold, ₹ saved vs baselines, metrics.json
```

```bash
dvc repro            # run changed stages only
dvc metrics show     # print metrics
dvc params diff      # compare params across commits
```

## API reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness + loaded model version |
| POST | `/predict` | One customer → probability, decision, top-3 reasons |
| POST | `/predict_batch` | CSV upload → predictions for all rows |
| POST | `/explain` | Full SHAP contribution breakdown |
| GET | `/metrics` | Prometheus metrics |

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 5, "Contract": "Month-to-month", "MonthlyCharges": 89.1,
    "TotalCharges": 445.5, "PaymentMethod": "Electronic check",
    "InternetService": "Fiber optic"
  }'
```

```json
{
  "churn_probability": 0.78,
  "will_target": true,
  "threshold": 0.18,
  "top_reasons": [
    {"feature": "Contract=Month-to-month", "impact": 0.31},
    {"feature": "tenure=5", "impact": 0.22},
    {"feature": "InternetService=Fiber optic", "impact": 0.14}
  ],
  "model_version": "3"
}
```

*(Example values are illustrative until the model is trained.)*

## Cost-based thresholding

For each candidate threshold `t`, using the validation set:

```
net_saving(t) = TP * (COST_CHURN * SAVE_RATE - COST_OFFER)
              - FP * COST_OFFER
```

`SAVE_RATE` is the share of targeted true churners the offer actually retains (default 1.0, configurable; set lower for realism). The threshold maximising `net_saving` is chosen on validation data and then **evaluated once on the untouched test set**.

Baselines on the same set:

- **Target no one:** `0` saved, all churners lost.
- **Target everyone:** `-(N * COST_OFFER) + churners * COST_CHURN * SAVE_RATE`.

## Model registry & champion/challenger

1. Each training run logs to MLflow; the best model is registered as a new version in **Staging**.
2. The retraining workflow compares the challenger (Staging) with the champion (Production) on the same fixed evaluation set.
3. Promotion happens **only if both** hold:
   - Net ₹ saved (challenger) > Net ₹ saved (champion)
   - ROC-AUC (challenger) ≥ ROC-AUC (champion)
4. Otherwise the challenger is archived and the workflow reports why.

## CI/CD

| Workflow | Trigger | Steps |
|---|---|---|
| `ci.yml` | PR, push | Ruff + Black check, pytest, build Docker images |
| `deploy.yml` | Push to `main` after CI passes | Push image, SSH to EC2, `docker compose up -d`, health check |
| `retrain.yml` | Weekly schedule / manual / drift alert | Pull data, train challenger, run promotion gate |

Required GitHub secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `EC2_HOST`, `EC2_SSH_KEY`, `MLFLOW_TRACKING_URI`. Prefer OIDC over long-lived keys where possible.

## Monitoring & drift

- **Evidently:** data drift and prediction drift reports comparing the training reference to recent production logs (`reports/drift/`).
- **Prometheus metrics:** request count, latency histogram, prediction probability histogram, positive-rate gauge.
- **Grafana:** dashboards for p50/p95/p99 latency, error rate, and prediction distribution over time.
- **Prediction log:** every request is stored (input hash, features, probability, decision, model version, timestamp) as JSONL/Parquet. Contains no direct identifiers.

Simulate drift:

```bash
python scripts/simulate_production.py --batches 10 --drift-start 5 \
  --monthly-charges-shift 1.25 --contract-shift month_to_month=0.15
```

## Deployment (EC2)

> **Cost warning:** a `t2.micro`/`t3.micro` is free-tier eligible for 12 months only. Stop the instance when not in use, release unused Elastic IPs, and set an AWS Budget alert at ₹100. S3 usage here is a few MB.

```bash
# on EC2
sudo apt update && sudo apt install -y docker.io docker-compose-plugin
git clone https://github.com/<your-username>/churn-mlops.git && cd churn-mlops
docker compose -f deploy/docker-compose.yml up -d
```

Nginx terminates traffic on port 80 and proxies to the API; only ports 22, 80 (and 443 if TLS) are open in the security group. Restrict SSH to your IP.

## Testing

```bash
pytest -q --cov=src
ruff check . && black --check .
```

Covered: data cleaning (blank `TotalCharges`), feature pipeline shape/leakage guards, threshold optimiser on a toy example, promotion gate logic, API schema validation, and `/predict` integration tests.

## Configuration & secrets

- Non-secret settings live in `params.yaml`.
- Secrets come from environment variables or GitHub/AWS secret stores. **Never commit** keys.

```bash
# .env.example
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
AWS_DEFAULT_REGION=ap-south-1
DVC_REMOTE_URL=s3://<your-bucket>/churn-mlops
MLFLOW_TRACKING_URI=http://localhost:5000
COST_OFFER=500
COST_CHURN=5000
```

## Design decisions & leakage prevention

- **Split before anything else.** Train / validation / test / production-holdout are separated first; all fitting happens on train only.
- **Preprocessing inside one sklearn `Pipeline`**, so imputers, encoders, and scalers never see validation/test data.
- **Imbalance handling (SMOTE / class weights) applied to training folds only**, never before the split or on evaluation data.
- **Threshold chosen on validation, reported on test.** Choosing and reporting on the same data inflates ₹ savings.
- **Hyperparameter tuning uses cross-validation on train**, not the test set.
- **No ID columns** (`customerID`) as features.
- **`TotalCharges`** has blank strings for `tenure = 0` customers; these are set to 0 (documented in `src/churn/data/clean.py`) rather than dropped silently.
- **Drift reference = training data**, not test data.

## Roadmap

- [ ] Phase 0: Overview, architecture, README
- [ ] Phase 1: Environment, Git, DVC + S3
- [ ] Phase 2: EDA and business insights
- [ ] Phase 3: Cleaning and feature engineering modules
- [ ] Phase 4: Baseline + MLflow
- [ ] Phase 5: Advanced models, Optuna, cost threshold
- [ ] Phase 6: SHAP
- [ ] Phase 7: DVC pipeline
- [ ] Phase 8: Model Registry + promotion
- [ ] Phase 9: FastAPI + Docker
- [ ] Phase 10: Streamlit dashboard
- [ ] Phase 11: EC2 + Nginx
- [ ] Phase 12: CI/CD + retraining gate
- [ ] Phase 13: Monitoring and drift
- [ ] Phase 14: Tests, polish, demo video

## License

MIT. See [LICENSE](LICENSE). Dataset is subject to its original Kaggle/IBM licence.
