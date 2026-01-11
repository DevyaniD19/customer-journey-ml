"""
Exploratory Data Analysis (EDA)
-------------------------------
Visualizations to understand customer journey patterns:
  - Journey stage distribution
  - Discovery channel effectiveness
  - Satisfaction by stage
  - Age bracket breakdown
  - Touchpoint analysis
  - Pain point distribution
  - Correlation heatmap
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import (
    COL_JOURNEY_STAGE, COL_DISCOVERY_CHANNEL, COL_SATISFACTION_RATING,
    COL_AGE_BRACKET, COL_FIRST_TOUCHPOINT, COL_PAIN_POINT,
    COL_RECOMMEND_SCORE, COL_BROWSING_FREQ, COL_HAS_PURCHASED,
    COL_CITY_TIER, COL_GENDER_LABEL, JOURNEY_STAGES_ORDERED,
)

# ── Consistent styling ──
PALETTE = "Set2"
FIG_DPI = 100


def plot_stage_distribution(df: pd.DataFrame, save_path: str = None):
    """Bar chart of how many respondents reached each journey stage."""
    fig, ax = plt.subplots(figsize=(9, 5))

    order = [s for s in JOURNEY_STAGES_ORDERED if s in df[COL_JOURNEY_STAGE].values]
    counts = df[COL_JOURNEY_STAGE].value_counts().reindex(order)

    colors = sns.color_palette(PALETTE, len(order))
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white")

    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2, str(val),
                ha="center", va="bottom", fontweight="bold", fontsize=10)

    ax.set_title("Respondents by Journey Stage", fontsize=14, fontweight="bold")
    ax.set_xlabel("Journey Stage")
    ax.set_ylabel("Count")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    return fig, ax


def plot_channel_vs_stage(df: pd.DataFrame, save_path: str = None):
    """Stacked bar: which discovery channels lead to which stages."""
    fig, ax = plt.subplots(figsize=(11, 6))

    ct = pd.crosstab(df[COL_DISCOVERY_CHANNEL], df[COL_JOURNEY_STAGE])
    order = [s for s in JOURNEY_STAGES_ORDERED if s in ct.columns]
    ct = ct[order]

    ct.plot(kind="bar", stacked=True, ax=ax, colormap="tab20c", edgecolor="white")

    ax.set_title("Discovery Channel → Journey Stage Reached", fontsize=14, fontweight="bold")
    ax.set_xlabel("Discovery Channel")
    ax.set_ylabel("Number of Respondents")
    ax.legend(title="Stage", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    return fig, ax


def plot_satisfaction_by_stage(df: pd.DataFrame, save_path: str = None):
    """Box plot of satisfaction ratings across journey stages."""
    fig, ax = plt.subplots(figsize=(9, 5))

    order = [s for s in JOURNEY_STAGES_ORDERED if s in df[COL_JOURNEY_STAGE].values]
    sns.boxplot(
        data=df, x=COL_JOURNEY_STAGE, y=COL_SATISFACTION_RATING,
        order=order, hue=COL_JOURNEY_STAGE, palette=PALETTE,
        legend=False, ax=ax,
    )

    ax.set_title("Satisfaction Rating by Journey Stage", fontsize=14, fontweight="bold")
    ax.set_xlabel("Journey Stage")
    ax.set_ylabel("Satisfaction (1-5)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    return fig, ax


def plot_age_breakdown(df: pd.DataFrame, save_path: str = None):
    """Grouped bar chart of age brackets per journey stage."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ct = pd.crosstab(df[COL_AGE_BRACKET], df[COL_JOURNEY_STAGE])
    order = [s for s in JOURNEY_STAGES_ORDERED if s in ct.columns]
    ct = ct[order]

    ct.plot(kind="bar", ax=ax, colormap="viridis", edgecolor="white")

    ax.set_title("Age Bracket Distribution Across Stages", fontsize=14, fontweight="bold")
    ax.set_xlabel("Age Bracket")
    ax.set_ylabel("Count")
    ax.legend(title="Stage", bbox_to_anchor=(1.02, 1))
    plt.xticks(rotation=0)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    return fig, ax


def plot_touchpoint_analysis(df: pd.DataFrame, save_path: str = None):
    """Pie chart of first touchpoint distribution."""
    fig, ax = plt.subplots(figsize=(8, 8))

    counts = df[COL_FIRST_TOUCHPOINT].value_counts()
    colors = sns.color_palette(PALETTE, len(counts))

    ax.pie(
        counts.values, labels=counts.index, autopct="%1.1f%%",
        colors=colors, startangle=140, pctdistance=0.85,
    )
    centre_circle = plt.Circle((0, 0), 0.55, fc="white")
    ax.add_artist(centre_circle)

    ax.set_title("First Touchpoint Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    return fig, ax


def plot_pain_points(df: pd.DataFrame, save_path: str = None):
    """Horizontal bar chart of reported pain points."""
    fig, ax = plt.subplots(figsize=(9, 5))

    counts = df[COL_PAIN_POINT].value_counts().sort_values()
    colors = sns.color_palette("Reds_r", len(counts))

    ax.barh(counts.index, counts.values, color=colors, edgecolor="white")
    ax.set_title("Customer Pain Points", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Respondents")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    return fig, ax


def plot_nps_distribution(df: pd.DataFrame, save_path: str = None):
    """Histogram of Net Promoter Score (recommend_score)."""
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        df[COL_RECOMMEND_SCORE].dropna(), bins=10, range=(0.5, 10.5),
        color="#5b9bd5", edgecolor="white", alpha=0.85,
    )
    ax.set_title("Recommend Score Distribution (NPS-style)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Recommend Score (1-10)")
    ax.set_ylabel("Frequency")
    ax.set_xticks(range(1, 11))
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    return fig, ax


def plot_correlation_heatmap(df_encoded: pd.DataFrame, save_path: str = None):
    """Correlation heatmap of all numeric/encoded features."""
    fig, ax = plt.subplots(figsize=(14, 10))

    numeric_df = df_encoded.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, ax=ax, linewidths=0.5, vmin=-1, vmax=1,
    )

    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    return fig, ax


def run_full_eda(df: pd.DataFrame, df_encoded: pd.DataFrame, output_dir: str = "outputs"):
    """Generate and save all EDA plots."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("Generating EDA plots...")

    plot_stage_distribution(df, os.path.join(output_dir, "stage_distribution.png"))
    plot_channel_vs_stage(df, os.path.join(output_dir, "channel_vs_stage.png"))
    plot_satisfaction_by_stage(df, os.path.join(output_dir, "satisfaction_by_stage.png"))
    plot_age_breakdown(df, os.path.join(output_dir, "age_breakdown.png"))
    plot_touchpoint_analysis(df, os.path.join(output_dir, "touchpoint_pie.png"))
    plot_pain_points(df, os.path.join(output_dir, "pain_points.png"))
    plot_nps_distribution(df, os.path.join(output_dir, "nps_distribution.png"))
    plot_correlation_heatmap(df_encoded, os.path.join(output_dir, "correlation_heatmap.png"))

    print(f"All EDA plots saved to {output_dir}/")
    plt.close("all")
