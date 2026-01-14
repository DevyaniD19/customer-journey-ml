"""
Machine Learning Models
-----------------------
Trains and evaluates classifiers to predict which journey stage a customer reaches.

Models included:
  1. Logistic Regression (baseline)
  2. Random Forest (ensemble)
  3. Gradient Boosting (optional comparison)

Outputs:
  - Classification report (precision, recall, F1 per stage)
  - Confusion matrix plot
  - Feature importance chart
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
from src.config import JOURNEY_STAGES_ORDERED, DEFAULT_RANDOM_STATE


def train_logistic_regression(X_train, y_train, seed=DEFAULT_RANDOM_STATE):
    """Train a Logistic Regression classifier."""
    clf = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        random_state=seed,
    )
    clf.fit(X_train, y_train)
    return clf


def train_random_forest(X_train, y_train, seed=DEFAULT_RANDOM_STATE):
    """Train a Random Forest classifier."""
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    return clf


def train_gradient_boosting(X_train, y_train, seed=DEFAULT_RANDOM_STATE):
    """Train a Gradient Boosting classifier."""
    clf = GradientBoostingClassifier(
        n_estimators=120,
        max_depth=5,
        learning_rate=0.1,
        random_state=seed,
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate_classifier(clf, X_test, y_test, target_encoder, model_name="Model"):
    """
    Evaluate a trained classifier and print results.

    Parameters
    ----------
    clf : fitted classifier
    X_test, y_test : test data
    target_encoder : LabelEncoder for journey_stage
    model_name : str

    Returns
    -------
    dict with accuracy, report_str, y_pred
    """
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    stage_labels = target_encoder.classes_
    report_str = classification_report(
        y_test, y_pred, target_names=stage_labels, zero_division=0,
    )

    print(f"\n{'=' * 50}")
    print(f"  {model_name} — Accuracy: {acc:.4f} ({acc * 100:.1f}%)")
    print(f"{'=' * 50}")
    print(report_str)

    return {"accuracy": acc, "report": report_str, "y_pred": y_pred}


def plot_confusion_matrix(
    y_true, y_pred, target_encoder, model_name="Model", save_path=None,
):
    """Plot a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))

    stage_labels = target_encoder.classes_
    cm = confusion_matrix(y_true, y_pred)

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=stage_labels, yticklabels=stage_labels,
        ax=ax, linewidths=0.5,
    )

    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Stage")
    ax.set_ylabel("Actual Stage")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
    return fig, ax


def plot_feature_importance(
    clf, feature_names, model_name="Model", top_n=12, save_path=None,
):
    """
    Plot feature importance (works for tree-based models).
    For logistic regression, uses coefficient magnitudes.
    """
    fig, ax = plt.subplots(figsize=(9, 6))

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        # For multi-class logistic regression, use mean absolute coefficient
        importances = np.mean(np.abs(clf.coef_), axis=0)
    else:
        print(f"Cannot extract feature importance from {model_name}")
        plt.close(fig)
        return None, None

    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=True)
    top_features = feat_imp.tail(top_n)

    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
    ax.barh(top_features.index, top_features.values, color=colors, edgecolor="white")

    ax.set_title(f"Top Feature Importances — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
    return fig, ax


def compare_models(X_train, y_train, X_test, y_test, target_encoder, feature_names):
    """
    Train and compare all three classifiers.

    Returns
    -------
    dict of {model_name: {clf, accuracy, y_pred, report}}
    """
    results = {}

    models = {
        "Logistic Regression": train_logistic_regression,
        "Random Forest": train_random_forest,
        "Gradient Boosting": train_gradient_boosting,
    }

    for name, train_fn in models.items():
        clf = train_fn(X_train, y_train)
        eval_result = evaluate_classifier(clf, X_test, y_test, target_encoder, name)
        results[name] = {
            "clf": clf,
            "accuracy": eval_result["accuracy"],
            "y_pred": eval_result["y_pred"],
            "report": eval_result["report"],
        }

    # Print comparison summary
    print(f"\n{'=' * 50}")
    print("  MODEL COMPARISON SUMMARY")
    print(f"{'=' * 50}")
    for name, res in results.items():
        print(f"  {name:25s} -> {res['accuracy'] * 100:.1f}%")
    print(f"{'=' * 50}")

    return results


def run_full_modeling(
    X_train, y_train, X_test, y_test,
    target_encoder, feature_names,
    output_dir="outputs",
):
    """Run all models, evaluate, and save plots."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    results = compare_models(
        X_train, y_train, X_test, y_test, target_encoder, feature_names,
    )

    for name, res in results.items():
        safe_name = name.lower().replace(" ", "_")
        plot_confusion_matrix(
            y_test, res["y_pred"], target_encoder, name,
            save_path=os.path.join(output_dir, f"cm_{safe_name}.png"),
        )
        plot_feature_importance(
            res["clf"], feature_names, name,
            save_path=os.path.join(output_dir, f"fi_{safe_name}.png"),
        )

    plt.close("all")
    return results
