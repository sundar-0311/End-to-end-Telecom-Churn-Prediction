"""The preprocessing pipeline. Fit it on TRAIN only; transform val/test/prod/API with it."""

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
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
            ("bin", "passthrough", BINARY_PASSTHROUGH),
        ],
        remainder="drop",  # drops customerID and the target if present
        verbose_feature_names_out=False,
    )
    encode.set_output(transform="pandas")  # keeps column names for SHAP later
    return Pipeline([("engineer", FeatureAdder()), ("encode", encode)])
