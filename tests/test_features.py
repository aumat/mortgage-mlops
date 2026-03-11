import sys
import os
sys.path.insert(0, os.getcwd())

import pandas as pd
import pytest
from src.features.build_features import (
    prepare_features,
    validate_columns,
    build_encoding_map,
    encode_categoricals
)

# Sample valid dataframe for testing
def make_sample_df():
    return pd.DataFrame([{
        "applicant_income":    85000,
        "co_applicant_income": 30000,
        "loan_amount":         250000,
        "loan_term_months":    360,
        "credit_score":        750,
        "employment_years":    5,
        "num_dependents":      1,
        "education":           "Graduate",
        "self_employed":       "No",
        "property_area":       "Urban",
        "approved":            1
    }])


def test_prepare_features_training():
    df = make_sample_df()
    X, y, encoding_map = prepare_features(df, is_training=True)
    assert X.shape[0] == 1
    assert y is not None
    assert encoding_map is not None


def test_prepare_features_inference():
    df = make_sample_df()
    _, _, encoding_map = prepare_features(df, is_training=True)

    # Remove target for inference
    df_inf = df.drop(columns=["approved"])
    X, y, _ = prepare_features(df_inf, encoding_map=encoding_map, is_training=False)
    assert X.shape[0] == 1
    assert y is None


def test_unseen_category_handled():
    df = make_sample_df()
    _, _, encoding_map = prepare_features(df, is_training=True)

    # Inject unseen category
    df_new = make_sample_df().drop(columns=["approved"])
    df_new["property_area"] = "Semi-Urban"

    # Should not crash ? unseen category maps to -1
    X, _, _ = prepare_features(df_new, encoding_map=encoding_map, is_training=False)
    assert X.shape[0] == 1


def test_missing_column_raises_error():
    df = make_sample_df().drop(columns=["credit_score"])
    with pytest.raises(ValueError, match="Missing columns"):
        validate_columns(df)


def test_inference_without_encoding_map_raises_error():
    df = make_sample_df().drop(columns=["approved"])
    with pytest.raises(ValueError, match="encoding_map must be provided"):
        prepare_features(df, is_training=False)
