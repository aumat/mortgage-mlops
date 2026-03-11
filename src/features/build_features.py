import pandas as pd
import pickle

NUMERIC_FEATURES = [
    "applicant_income",
    "co_applicant_income",
    "loan_amount",
    "loan_term_months",
    "credit_score",
    "employment_years",
    "num_dependents"
]

CATEGORICAL_FEATURES = [
    "education",
    "self_employed",
    "property_area"
]

TARGET = "approved"


def build_encoding_map(df):
    """
    Build a mapping dictionary from training data.
    We save this map and reuse it at inference time.
    Never refit on new/unseen data.
    
    Returns:
        encoding_map: dict of {column: {category: integer_code}}
    """
    encoding_map = {}
    for col in CATEGORICAL_FEATURES:
        unique_values = df[col].unique()
        # Assign integer code to each known category
        encoding_map[col] = {val: idx for idx, val in enumerate(unique_values)}
    return encoding_map


def encode_categoricals(df, encoding_map):
    """
    Encode categorical columns using a pre-built encoding map.
    
    Edge cases handled:
    - Unseen category at inference time → mapped to -1 (unknown)
    - Null/NaN values → mapped to -1 (unknown)
    
    Why -1 for unknowns?
    Tree-based models can handle -1 as a valid split value.
    It also makes unknowns clearly distinguishable from known categories.
    For models that cannot handle -1 (e.g., some neural nets),
    consider mapping to the most frequent category instead.
    """
    df = df.copy()
    for col in CATEGORICAL_FEATURES:
        if col not in encoding_map:
            # Edge case: column missing from map entirely (schema mismatch)
            raise ValueError(
                f"Column '{col}' not found in encoding map. "
                f"Was the model trained with this column?"
            )

        col_map = encoding_map[col]

        def safe_encode(val):
            if pd.isnull(val):
                # Edge case: null/NaN value not seen during training
                return -1
            if val not in col_map:
                # Edge case: new category not seen during training
                # e.g. training had ["Urban", "Suburban", "Rural"]
                # but inference receives "Semi-Urban"
                print(f"Warning: unseen category '{val}' in column '{col}'. Encoding as -1.")
                return -1
            return col_map[val]

        df[col] = df[col].apply(safe_encode)

    return df


def validate_columns(df):
    """
    Check that all expected columns are present in the dataframe.
    Catches schema mismatches early before training or inference.
    
    Edge cases handled:
    - Missing feature columns
    - Extra columns (allowed, just ignored)
    """
    expected = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    actual = set(df.columns)
    missing = expected - actual

    if missing:
        raise ValueError(
            f"Missing columns in input data: {missing}. "
            f"Check that your data matches the training schema."
        )


def prepare_features(df, encoding_map=None, is_training=True):
    """
    Full feature preparation:
      1. Validate columns
      2. Encode categoricals
      3. Return X, y (y is None at inference if TARGET not present)
    
    Args:
        df:            Input dataframe
        encoding_map:  Pre-built encoding map. Required at inference.
        is_training:   If True, builds encoding map from df.
                       If False, uses provided encoding_map.
    
    Returns:
        X:            Feature dataframe
        y:            Target series (None if not in df)
        encoding_map: The map used (useful to save after training)
    """

    # Step 1: validate columns are all present
    validate_columns(df)

    # Step 2: build or reuse encoding map
    if is_training:
        # Only fit the encoding map on training data
        encoding_map = build_encoding_map(df)
    else:
        # At inference, encoding_map must be provided
        if encoding_map is None:
            raise ValueError(
                "encoding_map must be provided when is_training=False. "
                "Load the saved encoding map from training."
            )

    # Step 3: encode categoricals
    df = encode_categoricals(df, encoding_map)

    # Step 4: separate features and target
    # At inference time, TARGET column may not exist
    if TARGET in df.columns:
        X = df.drop(columns=[TARGET])
        y = df[TARGET]
    else:
        X = df.copy()
        y = None

    return X, y, encoding_map