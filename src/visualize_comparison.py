"""
Visualization for multi-model comparison results.

Generates publication-ready charts:
    1. Bar chart comparing all models across all metrics
    2. Radar chart for multi-dimensional comparison
    3. Feature importance bar chart (for tree models)

Usage:
    python -m src.visualize_comparison
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from src.config import RESULTS_DIR


def plot_comparison_bars(results: list, save_dir):
    """Create grouped bar chart comparing all models."""
    models = [r["model"] for r in results]
    metrics = {
        "Binary\nAccuracy": [r["binary_accuracy"] for r in results],
        "Binary\nF1": [r["binary_f1"] for r in results],
        "AUC-ROC": [r["binary_auc_roc"] for r in results],
        "Severity\nAccuracy": [r["severity_accuracy"] for r in results],
        "Severity\nF1": [r["severity_weighted_f1"] for r in results],
    }

    x = np.arange(len(metrics))
    n_models = len(models)
    width = 0.15
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#FF9800", "#9C27B0", "#795548"]

    fig, ax = plt.subplots(figsize=(14, 7))

    for i, (model, color) in enumerate(zip(models, colors[:n_models])):
        values = [metrics[m][i] for m in metrics]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=model, color=color, alpha=0.85)

        # Add value labels on top of bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics.keys(), fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison - All Metrics", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3, label="Random baseline")

    plt.tight_layout()
    save_path = save_dir / "model_comparison_bars.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_radar_chart(results: list, save_dir):
    """Create radar/spider chart for multi-dimensional comparison."""
    metrics = ["Binary\nAccuracy", "Binary\nF1", "AUC-ROC",
               "Severity\nAccuracy", "Severity\nF1"]
    metric_keys = ["binary_accuracy", "binary_f1", "binary_auc_roc",
                   "severity_accuracy", "severity_weighted_f1"]

    models = [r["model"] for r in results]
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#FF9800", "#9C27B0", "#795548"]

    n_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for i, (r, color) in enumerate(zip(results, colors[:len(results)])):
        values = [r[k] for k in metric_keys]
        values += values[:1]  # Close
        ax.plot(angles, values, "o-", linewidth=2, label=r["model"], color=color)
        ax.fill(angles, values, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison - Radar Chart", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)

    plt.tight_layout()
    save_path = save_dir / "model_comparison_radar.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_feature_importances(importances: dict, save_dir):
    """Plot top feature importances for tree-based models."""
    for model_name, imp in importances.items():
        if isinstance(imp, dict) and "note" not in imp:
            features = list(imp.keys())[:15]
            values = [imp[f] for f in features]

            # Shorten feature names for readability
            short_names = []
            for f in features:
                parts = f.split("_")
                if len(parts) >= 3:
                    short_names.append(f"{parts[0]}_{parts[1]}_{parts[-1]}")
                else:
                    short_names.append(f)

            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.barh(range(len(values)), values, color="#2196F3", alpha=0.8)
            ax.set_yticks(range(len(values)))
            ax.set_yticklabels(short_names, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlabel("Importance Score")
            ax.set_title(f"Top 15 Feature Importances - {model_name.replace('_', ' ').title()}",
                         fontsize=13, fontweight="bold")
            ax.grid(axis="x", alpha=0.3)

            plt.tight_layout()
            save_path = save_dir / f"feature_importance_{model_name}.png"
            fig.savefig(save_path, dpi=150)
            plt.close(fig)
            print(f"  Saved: {save_path}")


def plot_training_time_comparison(results: list, save_dir):
    """Bar chart of training times."""
    models = [r["model"] for r in results]
    times = [r.get("training_time_s", 0) for r in results]
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#FF9800", "#9C27B0", "#795548"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(models, times, color=colors[:len(models)], alpha=0.85)

    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{t:.1f}s", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylabel("Training Time (seconds)", fontsize=12)
    ax.set_title("Training Time Comparison", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = save_dir / "training_time_comparison.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def main():
    print("Generating comparison visualizations...\n")

    # Load comparison results
    comp_path = RESULTS_DIR / "model_comparison.json"
    if not comp_path.exists():
        print(f"[ERROR] No comparison results found at {comp_path}")
        print("  Run: python -m src.compare_models")
        return

    with open(comp_path, "r") as f:
        comparison = json.load(f)

    results = comparison["models"]

    # Generate all plots
    plot_comparison_bars(results, RESULTS_DIR)
    plot_radar_chart(results, RESULTS_DIR)
    plot_training_time_comparison(results, RESULTS_DIR)

    # Feature importances
    imp_path = RESULTS_DIR / "feature_importances.json"
    if imp_path.exists():
        with open(imp_path, "r") as f:
            importances = json.load(f)
        plot_feature_importances(importances, RESULTS_DIR)

    print(f"\nAll visualizations saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
