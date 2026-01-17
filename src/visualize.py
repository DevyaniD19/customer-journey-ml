"""
Dashboard-Style Summary Visualizations
---------------------------------------
High-level charts that summarize the entire customer journey analysis
in a single multi-panel figure — similar to what a Power BI / Tableau
dashboard would show.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import (
    COL_JOURNEY_STAGE, COL_DISCOVERY_CHANNEL, COL_SATISFACTION_RATING,
    COL_RECOMMEND_SCORE, COL_HAS_PURCHASED, COL_REPEAT_BUYER,
    COL_REFERRED_OTHERS, JOURNEY_STAGES_ORDERED,
)


def create_summary_dashboard(df: pd.DataFrame, save_path: str = None):
    """
    Generate a 2×3 dashboard figure with key metrics at a glance.

    Panels:
      1. Funnel bar chart (journey stages)
      2. Conversion metrics (KPIs)
      3. Satisfaction vs. NPS scatter
      4. Channel effectiveness
      5. Repeat buyer rate by stage
      6. Drop-off waterfall
    """
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(
        "Customer Journey Analytics Dashboard",
        fontsize=18, fontweight="bold", y=1.02,
    )

    # ── Panel 1: Funnel stages ──
    ax = axes[0, 0]
    order = [s for s in JOURNEY_STAGES_ORDERED if s in df[COL_JOURNEY_STAGE].values]
    stage_counts = df[COL_JOURNEY_STAGE].value_counts().reindex(order).fillna(0)
    colors = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759", "#76b7b2"]
    ax.bar(stage_counts.index, stage_counts.values, color=colors[:len(order)], edgecolor="white")
    for i, (val) in enumerate(stage_counts.values):
        ax.text(i, val + 1, f"{int(val)}", ha="center", fontweight="bold")
    ax.set_title("Journey Funnel", fontweight="bold")
    ax.set_ylabel("Respondents")
    ax.tick_params(axis="x", rotation=15)

    # ── Panel 2: KPI cards ──
    ax = axes[0, 1]
    ax.axis("off")
    total = len(df)
    purchasers = df[COL_HAS_PURCHASED].sum()
    repeaters = df[COL_REPEAT_BUYER].sum()
    advocates = df[COL_REFERRED_OTHERS].sum()
    avg_sat = df[COL_SATISFACTION_RATING].mean()
    avg_nps = df[COL_RECOMMEND_SCORE].mean()

    kpis = [
        ("Total Respondents", f"{total}"),
        ("Purchase Rate", f"{purchasers / total * 100:.1f}%"),
        ("Repeat Rate", f"{repeaters / total * 100:.1f}%"),
        ("Advocacy Rate", f"{advocates / total * 100:.1f}%"),
        ("Avg Satisfaction", f"{avg_sat:.2f} / 5"),
        ("Avg NPS Score", f"{avg_nps:.1f} / 10"),
    ]

    for i, (label, value) in enumerate(kpis):
        y_pos = 0.88 - i * 0.15
        ax.text(0.1, y_pos, label, fontsize=12, transform=ax.transAxes, va="top")
        ax.text(0.75, y_pos, value, fontsize=14, fontweight="bold",
                transform=ax.transAxes, va="top", color="#2c6fbb")
    ax.set_title("Key Metrics", fontweight="bold")

    # ── Panel 3: Satisfaction vs NPS scatter ──
    ax = axes[0, 2]
    jittered_sat = df[COL_SATISFACTION_RATING] + np.random.uniform(-0.15, 0.15, len(df))
    jittered_nps = df[COL_RECOMMEND_SCORE] + np.random.uniform(-0.2, 0.2, len(df))
    ax.scatter(
        jittered_sat, jittered_nps,
        alpha=0.4, c="#5b9bd5", edgecolors="white", s=30,
    )
    ax.set_xlabel("Satisfaction (1-5)")
    ax.set_ylabel("Recommend Score (1-10)")
    ax.set_title("Satisfaction vs NPS", fontweight="bold")

    # ── Panel 4: Channel effectiveness ──
    ax = axes[1, 0]
    channel_purchase = (
        df.groupby(COL_DISCOVERY_CHANNEL)[COL_HAS_PURCHASED]
        .mean()
        .sort_values(ascending=True)
    )
    ax.barh(channel_purchase.index, channel_purchase.values * 100, color="#59a14f", edgecolor="white")
    ax.set_xlabel("Purchase Conversion %")
    ax.set_title("Channel → Purchase Rate", fontweight="bold")

    # ── Panel 5: Repeat rate by stage ──
    ax = axes[1, 1]
    repeat_by_stage = (
        df.groupby(COL_JOURNEY_STAGE)[COL_REPEAT_BUYER]
        .mean()
        .reindex(order)
        .fillna(0)
    )
    ax.bar(repeat_by_stage.index, repeat_by_stage.values * 100,
           color="#f28e2b", edgecolor="white")
    ax.set_ylabel("Repeat Buyer %")
    ax.set_title("Repeat Rate by Stage", fontweight="bold")
    ax.tick_params(axis="x", rotation=15)

    # ── Panel 6: Drop-off waterfall ──
    ax = axes[1, 2]
    cumulative = stage_counts.values
    drop_offs = []
    for i in range(1, len(cumulative)):
        drop_offs.append(cumulative[i - 1] - cumulative[i])
    stage_labels = [f"{order[i]}→{order[i + 1]}" for i in range(len(order) - 1)]

    bar_colors = ["#e15759" if d > 0 else "#59a14f" for d in drop_offs]
    ax.bar(stage_labels, drop_offs, color=bar_colors, edgecolor="white")
    ax.set_ylabel("Drop-off Count")
    ax.set_title("Stage-to-Stage Drop-off", fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.axhline(y=0, color="gray", linewidth=0.5)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"Dashboard saved to {save_path}")
    return fig


def create_model_comparison_chart(results: dict, save_path: str = None):
    """Bar chart comparing model accuracies."""
    fig, ax = plt.subplots(figsize=(8, 5))

    names = list(results.keys())
    accuracies = [results[n]["accuracy"] * 100 for n in names]
    colors = ["#4e79a7", "#59a14f", "#f28e2b"]

    bars = ax.bar(names, accuracies, color=colors[:len(names)], edgecolor="white")
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.5,
                f"{acc:.1f}%", ha="center", fontweight="bold", fontsize=12)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 105)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
    return fig, ax
