"""Column definitions shared by cleaning, features, the API and tests."""

from __future__ import annotations

ID_COL = "customerID"
TARGET = "Churn"

NUMERIC_BASE: list[str] = ["tenure", "MonthlyCharges", "TotalCharges"]
ENGINEERED: list[str] = ["n_addons", "avg_monthly_charge", "charge_delta"]
BINARY_PASSTHROUGH: list[str] = ["SeniorCitizen"]

ADDON_COLS: list[str] = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CATEGORICAL: list[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    *ADDON_COLS,
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# These labels repeat information already held in InternetService / PhoneService.
NO_SERVICE_LABELS: dict[str, str] = {
    "No internet service": "No",
    "No phone service": "No",
}
COLS_WITH_NO_SERVICE_LABEL: list[str] = [*ADDON_COLS, "MultipleLines"]

FEATURE_INPUT_COLS: list[str] = [*NUMERIC_BASE, *BINARY_PASSTHROUGH, *CATEGORICAL]
