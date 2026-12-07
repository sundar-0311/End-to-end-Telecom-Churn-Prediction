import pandas as pd
import pytest

from churn.data.clean import clean
from churn.schema import ID_COL, TARGET


def test_blank_total_charges_become_zero(raw_df: pd.DataFrame) -> None:
    out = clean(raw_df)
    assert out["TotalCharges"].dtype == float
    assert out["TotalCharges"].isna().sum() == 0
    assert (out.loc[out["tenure"] == 0, "TotalCharges"] == 0).all()


def test_blank_total_charges_with_tenure_raises(raw_df: pd.DataFrame) -> None:
    raw_df.loc[10, ["tenure", "TotalCharges"]] = [12, " "]
    with pytest.raises(ValueError, match="TotalCharges"):
        clean(raw_df)


def test_no_service_labels_are_mapped(raw_df: pd.DataFrame) -> None:
    out = clean(raw_df)
    assert "No internet service" not in set(out["TechSupport"])
    assert "No phone service" not in set(out["MultipleLines"])


def test_target_is_binary_int(raw_df: pd.DataFrame) -> None:
    out = clean(raw_df)
    assert set(out[TARGET].unique()) <= {0, 1}


def test_customer_id_kept_and_rows_preserved(raw_df: pd.DataFrame) -> None:
    out = clean(raw_df)
    assert ID_COL in out.columns
    assert len(out) == len(raw_df)
    assert out[ID_COL].tolist() == raw_df[ID_COL].tolist()


def test_works_without_target_for_inference(raw_df: pd.DataFrame) -> None:
    out = clean(raw_df.drop(columns=[TARGET]))
    assert TARGET not in out.columns


def test_does_not_mutate_input(raw_df: pd.DataFrame) -> None:
    before = raw_df.copy()
    clean(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)
