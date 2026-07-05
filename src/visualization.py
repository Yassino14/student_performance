"""Visualization helpers for the student performance project."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid")


def plot_correlation_matrix(df, output_path):
    """Save a correlation heatmap for numeric columns."""
    numeric_df = df.select_dtypes(include="number")
    correlation = numeric_df.corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_feature_importance(importance, output_path):
    """Save a bar chart of feature importance values."""
    importance_df = pd.DataFrame({"feature": importance.index, "importance": importance.values})

    plt.figure(figsize=(8, 5))
    sns.barplot(data=importance_df, x="importance", y="feature")
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_predictions(y_true, y_pred, output_path):
    """Save a scatter plot comparing actual and predicted values."""
    plt.figure(figsize=(8, 5))
    plt.scatter(y_true, y_pred, alpha=0.75)
    min_value = min(min(y_true), min(y_pred))
    max_value = max(max(y_true), max(y_pred))
    plt.plot([min_value, max_value], [min_value, max_value], "r--")
    plt.xlabel("Actual Score")
    plt.ylabel("Predicted Score")
    plt.title("Actual vs Predicted Scores")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def create_all_plots(df, importance, y_true, y_pred, output_dir):
    """Create the full set of plots and ensure the output directory exists."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_correlation_matrix(df, output_dir / "heatmap.png")
    plot_feature_importance(importance, output_dir / "importance.png")
    plot_predictions(y_true, y_pred, output_dir / "prediction.png")
