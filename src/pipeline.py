"""
End-to-End Pipeline
-------------------
Orchestrates the full workflow:
  1. Generate synthetic data (or load existing CSVs)
  2. Preprocess & clean
  3. Run exploratory data analysis
  4. Train & evaluate ML models
  5. Create summary dashboard
"""

import os
import sys

# Ensure project root is on the path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.generate_data import generate_and_save
from src.preprocess import run_full_preprocessing
from src.eda import run_full_eda
from src.model import run_full_modeling
from src.visualize import create_summary_dashboard, create_model_comparison_chart


def run_pipeline(
    data_dir: str = None,
    output_dir: str = None,
    n_respondents: int = 400,
    skip_eda: bool = False,
):
    """
    Run the complete customer journey analytics pipeline.

    Parameters
    ----------
    data_dir : str
        Directory for input/output data files.
    output_dir : str
        Directory for saving plots and reports.
    n_respondents : int
        Number of synthetic respondents to generate.
    skip_eda : bool
        If True, skip EDA plot generation (faster).
    """
    if data_dir is None:
        data_dir = os.path.join(PROJECT_ROOT, "data")
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, "outputs")

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # ── Step 1: Generate data ──
    print("\n" + "=" * 60)
    print("  STEP 1: Generating synthetic survey & product data")
    print("=" * 60)
    survey_df, product_df = generate_and_save(data_dir, n_respondents)

    survey_path = os.path.join(data_dir, "customer_survey.csv")
    product_path = os.path.join(data_dir, "product_catalog.csv")

    # Also save the cleaned/merged version
    # ── Step 2: Preprocess ──
    print("\n" + "=" * 60)
    print("  STEP 2: Preprocessing & cleaning data")
    print("=" * 60)
    (
        cleaned_df, encoded_df, label_encs, target_enc,
        X_train, X_test, y_train, y_test, feat_names,
    ) = run_full_preprocessing(survey_path, product_path)

    # Save cleaned data
    cleaned_path = os.path.join(data_dir, "cleaned_merged.csv")
    cleaned_df.to_csv(cleaned_path, index=False)
    print(f"Cleaned data saved to {cleaned_path}")

    # ── Step 3: EDA ──
    if not skip_eda:
        print("\n" + "=" * 60)
        print("  STEP 3: Exploratory Data Analysis")
        print("=" * 60)
        run_full_eda(cleaned_df, encoded_df, output_dir)
    else:
        print("\n[Skipping EDA plots]")

    # ── Step 4: ML Models ──
    print("\n" + "=" * 60)
    print("  STEP 4: Training & evaluating ML models")
    print("=" * 60)
    model_results = run_full_modeling(
        X_train, y_train, X_test, y_test,
        target_enc, feat_names, output_dir,
    )

    # ── Step 5: Dashboard ──
    print("\n" + "=" * 60)
    print("  STEP 5: Creating summary dashboard")
    print("=" * 60)
    create_summary_dashboard(
        cleaned_df,
        save_path=os.path.join(output_dir, "dashboard.png"),
    )
    create_model_comparison_chart(
        model_results,
        save_path=os.path.join(output_dir, "model_comparison.png"),
    )

    # ── Done ──
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Data files     : {data_dir}/")
    print(f"  Output plots   : {output_dir}/")
    print(f"  Total records  : {len(cleaned_df)}")
    print(f"  Best model     : ", end="")
    best = max(model_results.items(), key=lambda x: x[1]["accuracy"])
    print(f"{best[0]} ({best[1]['accuracy'] * 100:.1f}%)")
    print("=" * 60)

    return cleaned_df, model_results


if __name__ == "__main__":
    run_pipeline()
