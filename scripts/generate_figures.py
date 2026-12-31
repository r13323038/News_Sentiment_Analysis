"""Generate publication-quality research figures from saved experiment metrics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from finbert_analysis.config import get_project_root

PALETTE = {
    "navy": "#1B365D",
    "steel": "#4A777A",
    "slate": "#6C7A89",
    "amber": "#C68B59",
    "crimson": "#9E3B33",
    "light_gray": "#E5E8EC",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def plot_dataset_distribution(audit: dict, out_path: Path) -> None:
    counts = audit["class_counts"]
    labels = ["Neutral", "Positive", "Negative"]
    values = [counts.get("neutral", 0), counts.get("positive", 0), counts.get("negative", 0)]
    colors = [PALETTE["slate"], PALETTE["steel"], PALETTE["crimson"]]
    total = sum(values)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="none")
    for bar, val in zip(bars, values):
        pct = 100.0 * val / total if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + total * 0.015,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#222222",
        )
    ax.set_title("Financial PhraseBank (50% Agreement) Class Distribution")
    ax.set_ylabel("Number of Sentences")
    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#CCCCCC")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(comparison: dict, out_path: Path) -> None:
    models = list(comparison["models"].keys())
    acc = [comparison["models"][m]["accuracy"] for m in models]
    macro_f1 = [comparison["models"][m]["macro_f1"] for m in models]
    weighted_f1 = [comparison["models"][m]["weighted_f1"] for m in models]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    b1 = ax.bar(x - width, acc, width, label="Accuracy", color=PALETTE["navy"])
    b2 = ax.bar(x, macro_f1, width, label="Macro F1", color=PALETTE["steel"])
    b3 = ax.bar(x + width, weighted_f1, width, label="Weighted F1", color=PALETTE["amber"])

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#222222",
            )

    ax.set_title("Sentiment Classification Performance on Held-Out Test Split")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=10, ha="right")
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#CCCCCC")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(comparison: dict, out_path: Path) -> None:
    models = [m for m in comparison["models"].keys() if m != "Majority Baseline"]
    classes = ["positive", "negative", "neutral"]
    x = np.arange(len(classes))
    width = 0.8 / max(len(models), 1)
    colors = [PALETTE["slate"], PALETTE["steel"], PALETTE["navy"]]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, model_name in enumerate(models):
        vals = [comparison["models"][model_name]["per_class"][c]["f1"] for c in classes]
        offset = (i - (len(models) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=model_name, color=colors[i % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_title("Per-Class F1 Score Comparison (Test Split)")
    ax.set_ylabel("F1 Score")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in classes])
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#CCCCCC")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(comparison: dict, out_path: Path) -> None:
    target_models = [
        m for m in ("TF-IDF + Logistic Regression", "Original FinBERT", "Fine-tuned FinBERT")
        if m in comparison["models"]
    ]
    n = len(target_models)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.0))
    if n == 1:
        axes = [axes]

    for ax, model_name in zip(axes, target_models):
        cm_info = comparison["models"][model_name]["confusion_matrix"]
        cm = np.asarray(cm_info["matrix"], dtype=int)
        labels = [lbl.capitalize() for lbl in cm_info["labels"]]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            linewidths=0.5,
            linecolor="#EEEEEE",
        )
        ax.set_title(model_name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Confusion Matrices on Held-Out Test Split", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    root = get_project_root()
    metrics_dir = root / "results" / "metrics"
    figures_dir = root / "results" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    audit = json.loads((metrics_dir / "dataset_audit.json").read_text(encoding="utf-8"))
    comparison = json.loads((metrics_dir / "model_comparison.json").read_text(encoding="utf-8"))

    plot_dataset_distribution(audit, figures_dir / "dataset_distribution.png")
    plot_model_comparison(comparison, figures_dir / "model_comparison.png")
    plot_per_class_f1(comparison, figures_dir / "per_class_f1.png")
    plot_confusion_matrices(comparison, figures_dir / "confusion_matrices.png")
    print(f"Saved 4 figures to {figures_dir}")


if __name__ == "__main__":
    main()
