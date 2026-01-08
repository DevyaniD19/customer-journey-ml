"""
Data Preprocessing & Cleaning
------------------------------
Handles:
  - Loading raw CSVs
  - Merging survey + product data
  - Handling missing values
  - Removing duplicates
  - Encoding categorical features for ML
  - Train/test splitting
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from src.config import (
    COL_RESPONDENT_ID, COL_PREFERRED_CATEGORY, COL_CATEGORY_NAME,
    COL_JOURNEY_STAGE, COL_SATISFACTION_RATING, COL_RECOMMEND_SCORE,
    COL_BROWSING_FREQ, COL_PAIN_POINT, COL_PRODUCT_ID,
    COL_AVG_REVIEW_STARS, COL_PRICE_TIER,
    DEFAULT_TEST_RATIO, DEFAULT_RANDOM_STATE,
)


def load_datasets(survey_path: str, product_path: str):
    """Load survey and product CSVs into DataFrames."""
    survey_df = pd.read_csv(survey_path)
    product_df = pd.read_csv(product_path)
    print(f"Loaded survey : {survey_df.shape}")
    print(f"Loaded product: {product_df.shape}")
    return survey_df, product_df


def merge_datasets(survey_df: pd.DataFrame, product_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge survey data with aggregated product stats.

    For each product category, compute average review stars and most common
    price tier, then join onto the survey via preferred_category.
    """
    # Aggregate product info per category
    cat_stats = (
        product_df.groupby(COL_CATEGORY_NAME)
        .agg(
            category_avg_stars=(COL_AVG_REVIEW_STARS, "mean"),
            category_product_count=(COL_PRODUCT_ID, "count"),
            category_top_price=(COL_PRICE_TIER, lambda x: x.mode().iloc[0]),
        )
        .reset_index()
    )

    # Merge onto survey
    merged = survey_df.merge(
        cat_stats,
        left_on=COL_PREFERRED_CATEGORY,
        right_on=COL_CATEGORY_NAME,
        how="left",
    )

    # Drop redundant column
    if COL_CATEGORY_NAME in merged.columns:
        merged = merged.drop(columns=[COL_CATEGORY_NAME])

    print(f"Merged dataset: {merged.shape}")
    return merged


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill or drop missing values."""
    cleaned = df.copy()

    # Numeric columns: fill with median
    for col in [COL_RECOMMEND_SCORE, COL_BROWSING_FREQ, "category_avg_stars"]:
        if col in cleaned.columns and cleaned[col].isna().any():
            median_val = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(median_val)

    # Categorical columns: fill with mode
    for col in [COL_PAIN_POINT, "category_top_price"]:
        if col in cleaned.columns and cleaned[col].isna().any():
            mode_val = cleaned[col].mode().iloc[0]
            cleaned[col] = cleaned[col].fillna(mode_val)

    # Drop any remaining rows with nulls
    before = len(cleaned)
    cleaned = cleaned.dropna()
    dropped = before - len(cleaned)
    if dropped > 0:
        print(f"Dropped {dropped} rows with remaining nulls")

    return cleaned


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate respondent entries."""
    before = len(df)
    df = df.drop_duplicates(subset=[COL_RESPONDENT_ID], keep="first")
    removed = before - len(df)
    if removed > 0:
        print(f"Removed {removed} duplicate respondents")
    return df.reset_index(drop=True)


def encode_features(df: pd.DataFrame):
    """
    Encode categorical columns for ML.

    Returns
    -------
    df_encoded : pd.DataFrame
        DataFrame with encoded features.
    label_encoders : dict
        Mapping of column_name -> fitted LabelEncoder.
    target_encoder : LabelEncoder
        Encoder for the target column (journey_stage).
    """
    df_encoded = df.copy()
    label_encoders = {}

    # Columns to label-encode
    cat_cols = [
        "age_bracket",
        "gender_label",
        "city_tier",
        "discovery_channel",
        "first_touchpoint",
        "pain_point",
        "preferred_category",
        "category_top_price",
    ]

    for col in cat_cols:
        if col in df_encoded.columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            label_encoders[col] = le

    # Boolean columns to int
    bool_cols = ["has_purchased", "repeat_buyer", "left_review", "referred_others"]
    for col in bool_cols:
        if col in df_encoded.columns:
            df_encoded[col] = df_encoded[col].astype(int)

    # Encode target
    target_enc = LabelEncoder()
    df_encoded[COL_JOURNEY_STAGE] = target_enc.fit_transform(
        df_encoded[COL_JOURNEY_STAGE]
    )

    return df_encoded, label_encoders, target_enc


def prepare_ml_data(
    df_encoded: pd.DataFrame,
    test_ratio: float = DEFAULT_TEST_RATIO,
    seed: int = DEFAULT_RANDOM_STATE,
):
    """
    Split encoded data into features (X) and target (y), then train/test split.

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_names
    """
    # Drop non-feature columns
    drop_cols = [COL_RESPONDENT_ID, COL_JOURNEY_STAGE]
    feature_cols = [c for c in df_encoded.columns if c not in drop_cols]

    X = df_encoded[feature_cols].values
    y = df_encoded[COL_JOURNEY_STAGE].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=seed, stratify=y,
    )

    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set : {X_test.shape[0]} samples")

    return X_train, X_test, y_train, y_test, feature_cols


def run_full_preprocessing(survey_path: str, product_path: str):
    """
    End-to-end preprocessing pipeline.

    Returns
    -------
    cleaned_df, df_encoded, label_encoders, target_encoder,
    X_train, X_test, y_train, y_test, feature_names
    """
    survey_df, product_df = load_datasets(survey_path, product_path)
    merged = merge_datasets(survey_df, product_df)
    cleaned = handle_missing_values(merged)
    cleaned = drop_duplicates(cleaned)
    df_encoded, label_encoders, target_enc = encode_features(cleaned)
    X_train, X_test, y_train, y_test, feat_names = prepare_ml_data(df_encoded)

    return (
        cleaned, df_encoded, label_encoders, target_enc,
        X_train, X_test, y_train, y_test, feat_names,
    )
