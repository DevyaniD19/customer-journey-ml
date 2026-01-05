"""
Synthetic Data Generator
------------------------
Creates two CSV files that mimic real survey + product data:
  1. customer_survey.csv  – one row per respondent
  2. product_catalog.csv  – one row per product

The generator embeds realistic correlations:
  - Higher satisfaction → more likely to reach Purchase/Retention/Advocacy
  - Younger users → more Instagram/Influencer discovery
  - Repeat buyers → higher recommend scores
"""

import numpy as np
import pandas as pd
from src.config import (
    COL_RESPONDENT_ID, COL_AGE_BRACKET, COL_GENDER_LABEL, COL_CITY_TIER,
    COL_DISCOVERY_CHANNEL, COL_FIRST_TOUCHPOINT, COL_BROWSING_FREQ,
    COL_SATISFACTION_RATING, COL_RECOMMEND_SCORE, COL_HAS_PURCHASED,
    COL_REPEAT_BUYER, COL_LEFT_REVIEW, COL_REFERRED_OTHERS,
    COL_PAIN_POINT, COL_JOURNEY_STAGE, COL_PREFERRED_CATEGORY,
    COL_PRODUCT_ID, COL_CATEGORY_NAME, COL_PRICE_TIER, COL_AVG_REVIEW_STARS,
    AGE_BRACKETS, GENDER_OPTIONS, CITY_TIERS, DISCOVERY_CHANNELS,
    TOUCHPOINTS, PRODUCT_CATEGORIES, PRICE_TIERS, PAIN_POINTS,
    JOURNEY_STAGES_ORDERED, DEFAULT_SAMPLE_SIZE, DEFAULT_RANDOM_STATE,
)


def _assign_journey_stage(row, rng):
    """
    Determine which funnel stage a respondent reaches based on their attributes.
    This embeds realistic drop-off logic.
    """
    satisfaction = row[COL_SATISFACTION_RATING]
    purchased = row[COL_HAS_PURCHASED]
    is_repeat = row[COL_REPEAT_BUYER]
    wrote_review = row[COL_LEFT_REVIEW]
    did_refer = row[COL_REFERRED_OTHERS]

    # Advocacy: referred others AND repeat buyer
    if did_refer and is_repeat and satisfaction >= 4:
        return "Advocacy"

    # Retention: repeat buyer or left a review
    if is_repeat or (wrote_review and purchased):
        return "Retention"

    # Purchase: completed at least one purchase
    if purchased:
        return "Purchase"

    # Consideration: browsed frequently or moderate satisfaction
    if row[COL_BROWSING_FREQ] >= 3 or satisfaction >= 3:
        return "Consideration"

    # Awareness: everyone else
    return "Awareness"


def build_survey_dataset(
    n_respondents: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """
    Generate synthetic customer survey data.

    Parameters
    ----------
    n_respondents : int
        Number of survey respondents to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
    """
    rng = np.random.RandomState(seed)

    records = []
    for i in range(1, n_respondents + 1):
        age = rng.choice(AGE_BRACKETS, p=[0.30, 0.30, 0.20, 0.12, 0.08])

        # Younger users skew toward social channels
        if age in ("18-24", "25-34"):
            channel_probs = [0.30, 0.15, 0.10, 0.15, 0.10, 0.15, 0.05]
        else:
            channel_probs = [0.10, 0.10, 0.25, 0.25, 0.10, 0.05, 0.15]

        discovery = rng.choice(DISCOVERY_CHANNELS, p=channel_probs)
        touchpoint = rng.choice(TOUCHPOINTS, p=[0.35, 0.30, 0.10, 0.20, 0.05])
        gender = rng.choice(GENDER_OPTIONS, p=[0.45, 0.42, 0.08, 0.05])
        city = rng.choice(CITY_TIERS, p=[0.50, 0.30, 0.20])
        browsing = int(rng.choice([1, 2, 3, 4, 5], p=[0.10, 0.20, 0.30, 0.25, 0.15]))
        satisfaction = int(rng.choice([1, 2, 3, 4, 5], p=[0.05, 0.10, 0.25, 0.35, 0.25]))

        # Purchase likelihood increases with satisfaction
        purchase_prob = min(0.95, 0.15 + satisfaction * 0.15)
        purchased = bool(rng.random() < purchase_prob)

        # Repeat buying correlates with satisfaction & purchase
        repeat = purchased and (rng.random() < (0.1 + satisfaction * 0.12))

        # NPS-style recommend score
        base_nps = satisfaction * 1.8 + rng.normal(0, 1)
        nps = int(np.clip(round(base_nps), 1, 10))

        # Review & referral
        review = purchased and (rng.random() < 0.35)
        referred = repeat and (rng.random() < 0.4 + satisfaction * 0.08)

        # Pain point — satisfied users less likely to report problems
        if satisfaction >= 4:
            pain = rng.choice(PAIN_POINTS, p=[0.05, 0.05, 0.05, 0.03, 0.02, 0.05, 0.75])
        else:
            pain = rng.choice(PAIN_POINTS, p=[0.20, 0.15, 0.20, 0.15, 0.10, 0.10, 0.10])

        preferred_cat = rng.choice(PRODUCT_CATEGORIES)

        row = {
            COL_RESPONDENT_ID: f"R{i:04d}",
            COL_AGE_BRACKET: age,
            COL_GENDER_LABEL: gender,
            COL_CITY_TIER: city,
            COL_DISCOVERY_CHANNEL: discovery,
            COL_FIRST_TOUCHPOINT: touchpoint,
            COL_BROWSING_FREQ: browsing,
            COL_SATISFACTION_RATING: satisfaction,
            COL_RECOMMEND_SCORE: nps,
            COL_HAS_PURCHASED: purchased,
            COL_REPEAT_BUYER: repeat,
            COL_LEFT_REVIEW: review,
            COL_REFERRED_OTHERS: referred,
            COL_PAIN_POINT: pain,
            COL_PREFERRED_CATEGORY: preferred_cat,
        }

        # Assign journey stage deterministically from attributes
        row[COL_JOURNEY_STAGE] = _assign_journey_stage(row, rng)
        records.append(row)

    df = pd.DataFrame(records)

    # Inject ~5 % missing values in a few columns (realistic survey gaps)
    for col in [COL_PAIN_POINT, COL_RECOMMEND_SCORE, COL_BROWSING_FREQ]:
        mask = rng.random(len(df)) < 0.05
        df.loc[mask, col] = np.nan

    return df


def build_product_catalog(seed: int = DEFAULT_RANDOM_STATE) -> pd.DataFrame:
    """
    Generate a small product catalog dataset.

    Returns
    -------
    pd.DataFrame
    """
    rng = np.random.RandomState(seed)
    records = []

    for idx, cat in enumerate(PRODUCT_CATEGORIES, start=1):
        n_products = rng.randint(5, 15)
        for p in range(n_products):
            records.append(
                {
                    COL_PRODUCT_ID: f"P{idx:02d}{p + 1:03d}",
                    COL_CATEGORY_NAME: cat,
                    COL_PRICE_TIER: rng.choice(PRICE_TIERS, p=[0.30, 0.45, 0.25]),
                    COL_AVG_REVIEW_STARS: round(rng.uniform(2.5, 5.0), 1),
                }
            )

    return pd.DataFrame(records)


def generate_and_save(
    output_dir: str = "data",
    n_respondents: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_RANDOM_STATE,
):
    """Generate both datasets and save as CSV."""
    import os

    os.makedirs(output_dir, exist_ok=True)

    survey_df = build_survey_dataset(n_respondents, seed)
    product_df = build_product_catalog(seed)

    survey_path = os.path.join(output_dir, "customer_survey.csv")
    product_path = os.path.join(output_dir, "product_catalog.csv")

    survey_df.to_csv(survey_path, index=False)
    product_df.to_csv(product_path, index=False)

    print(f"Survey data  : {survey_path}  ({len(survey_df)} rows)")
    print(f"Product data : {product_path}  ({len(product_df)} rows)")

    return survey_df, product_df


if __name__ == "__main__":
    generate_and_save()
