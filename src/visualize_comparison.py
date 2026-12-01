"""Generate comparative performance visualizations for AvianVision models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_ROOT = PROJECT_ROOT / "reports"
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "models"

PALETTE: Dict[str, str] = {
    "EfficientNetB0": "#1f77b4",
    "MobileNetV2": "#2ca02c",
    "Custom CNN": "#ff7f0e",
}


def plot_classification_metrics(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot grouped bars for Accuracy, Macro Precision, Macro Recall, and Macro F1."""
    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro Precision"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro F1-Score"),
    ]
    architectures = summary_df["architecture"].tolist()
    x = np.arange(len(metrics))
    width = 0.25 if len(architectures) >= 3 else 0.32

    fig, ax = plt.subplots(figsize=(10, 5.5))
    offsets = np.linspace(
        -width * (len(architectures) - 1) / 2,
        width * (len(architectures) - 1) / 2,
        len(architectures),
    )

    for idx, arch in enumerate(architectures):
        row = summary_df.loc[summary_df["architecture"] == arch].iloc[0]
        values = [float(row[col]) * 100.0 for col, _ in metrics]
        bars = ax.bar(
            x + offsets[idx],
            values,
            width=width,
            label=arch,
            color=PALETTE.get(arch),
            edgecolor="black",
            linewidth=0.6,
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.0,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=10)
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_ylim(0, 110)
    ax.set_title("Classification Performance Comparison Across Architectures", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_efficiency_tradeoff(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Plot Accuracy vs Inference Latency (bubble=Model Size) and Model Size bars."""
    fig, (ax_scatter, ax_size) = plt.subplots(1, 2, figsize=(12, 5))

    for _, row in summary_df.iterrows():
        arch = str(row["architecture"])
        lat = float(row["batch_ms_per_image"])
        acc = float(row["accuracy"]) * 100.0
        size_mb = float(row["model_size_mb"])
        color = PALETTE.get(arch, "#555555")

        ax_scatter.scatter(
            lat,
            acc,
            s=max(size_mb * 28.0, 120.0),
            color=color,
            alpha=0.78,
            edgecolors="black",
            linewidth=1.0,
            label=f"{arch} ({size_mb:.1f} MB)",
        )
        ax_scatter.annotate(
            arch,
            (lat, acc),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    ax_scatter.set_xlabel("Batch Inference Latency (ms / image)", fontsize=10)
    ax_scatter.set_ylabel("Accuracy (%)", fontsize=10)
    ax_scatter.set_title("Accuracy vs. Inference Latency\n(Bubble Area ~ Model Size)", fontsize=11, fontweight="bold")
    ax_scatter.set_ylim(0, 108)
    ax_scatter.grid(True, linestyle="--", alpha=0.4)
    ax_scatter.legend(loc="lower right", fontsize=8.5)

    architectures = summary_df["architecture"].tolist()
    sizes = summary_df["model_size_mb"].astype(float).tolist()
    params_m = (summary_df["total_params"].astype(float) / 1e6).tolist()
    colors = [PALETTE.get(a, "#555555") for a in architectures]

    bars = ax_size.bar(architectures, sizes, color=colors, edgecolor="black", linewidth=0.6)
    for bar, size_val, param_val in zip(bars, sizes, params_m):
        ax_size.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(sizes) * 0.02,
            f"{size_val:.2f} MB\n({param_val:.2f}M params)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax_size.set_ylabel("Saved Model Size (MB)", fontsize=10)
    ax_size.set_ylim(0, max(sizes) * 1.25 if sizes else 10)
    ax_size.set_title("Storage Footprint & Parameter Count", fontsize=11, fontweight="bold")
    ax_size.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _load_combined_history(paths: List[Path]) -> Optional[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    epoch_offset = 0
    for path in paths:
        if path.exists() and path.stat().st_size > 0:
            df = pd.read_csv(path)
            if not df.empty:
                df = df.copy()
                df["combined_epoch"] = np.arange(epoch_offset, epoch_offset + len(df))
                epoch_offset += len(df)
                frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else None


def plot_training_curves(model_root: Path, output_path: Path) -> None:
    """Plot training and validation accuracy/loss curves for all models with history CSVs."""
    history_sources: List[Tuple[str, List[Path]]] = [
        ("EfficientNetB0", [model_root / "efficientnet_history.csv"]),
        (
            "MobileNetV2",
            [
                model_root / "mobilenetv2_frozen_history.csv",
                model_root / "mobilenetv2_finetuned_history.csv",
            ],
        ),
        ("Custom CNN", [model_root / "custom_cnn_history.csv"]),
    ]

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(13, 5))
    plotted = 0

    for arch, paths in history_sources:
        df = _load_combined_history(paths)
        if df is None:
            continue
        plotted += 1
        color = PALETTE.get(arch, "#555555")
        epochs = df["combined_epoch"] + 1

        ax_acc.plot(epochs, df["accuracy"] * 100.0, linestyle="--", color=color, alpha=0.7, label=f"{arch} (Train)")
        ax_acc.plot(epochs, df["val_accuracy"] * 100.0, linestyle="-", linewidth=2.0, color=color, label=f"{arch} (Val)")

        ax_loss.plot(epochs, df["loss"], linestyle="--", color=color, alpha=0.7, label=f"{arch} (Train)")
        ax_loss.plot(epochs, df["val_loss"], linestyle="-", linewidth=2.0, color=color, label=f"{arch} (Val)")

    if plotted == 0:
        plt.close(fig)
        return

    ax_acc.set_title("Training & Validation Accuracy", fontsize=11, fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.grid(True, linestyle="--", alpha=0.4)
    ax_acc.legend(fontsize=8, ncol=2)

    ax_loss.set_title("Training & Validation Loss", fontsize=11, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrices(
    summary_df: pd.DataFrame,
    class_names: List[str],
    report_root: Path,
    output_path: Path,
) -> None:
    """Plot side-by-side normalized confusion matrices for evaluated models."""
    available: List[Tuple[str, np.ndarray]] = []
    for _, row in summary_df.iterrows():
        cm_path = report_root / f"confusion_matrix_{row['model_key']}.csv"
        if cm_path.exists():
            cm_df = pd.read_csv(cm_path, index_col=0)
            available.append((str(row["architecture"]), cm_df.to_numpy(dtype=float)))

    if not available:
        return

    short_labels = [name.split(".", 1)[-1].replace("_", " ") for name in class_names]
    fig, axes = plt.subplots(1, len(available), figsize=(7 * len(available), 6.5))
    if len(available) == 1:
        axes = [axes]

    for ax, (arch, cm) in zip(axes, available):
        row_sums = cm.sum(axis=1, keepdims=True)
        norm_cm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
        im = ax.imshow(norm_cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(f"{arch} (Row-Normalized)", fontsize=11, fontweight="bold")
        ticks = np.arange(len(short_labels))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(short_labels, rotation=90, fontsize=7)
        ax.set_yticklabels(short_labels, fontsize=7)
        ax.set_xlabel("Predicted Species", fontsize=9)
        ax.set_ylabel("True Species", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def generate_all_visualizations(
    summary_df: pd.DataFrame,
    class_names: List[str],
    report_root: Path = DEFAULT_REPORT_ROOT,
    model_root: Path = DEFAULT_MODEL_ROOT,
) -> List[Path]:
    """Generate all comparative performance plots and return their file paths."""
    fig_dir = report_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    outputs: List[Path] = []
    metrics_path = fig_dir / "classification_metrics_comparison.png"
    plot_classification_metrics(summary_df, metrics_path)
    outputs.append(metrics_path)

    tradeoff_path = fig_dir / "efficiency_tradeoff.png"
    plot_efficiency_tradeoff(summary_df, tradeoff_path)
    outputs.append(tradeoff_path)

    curves_path = fig_dir / "training_curves_comparison.png"
    plot_training_curves(model_root, curves_path)
    if curves_path.exists():
        outputs.append(curves_path)

    cm_path = fig_dir / "confusion_matrices_comparison.png"
    plot_confusion_matrices(summary_df, class_names, report_root, cm_path)
    if cm_path.exists():
        outputs.append(cm_path)

    print("Generated comparative visualizations:")
    for path in outputs:
        display_path = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
        print(f"  - {display_path}")
    return outputs


def main() -> None:
    summary_path = DEFAULT_REPORT_ROOT / "comparison_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"{summary_path} not found. Run `python src/compare_models.py` first."
        )
    summary_df = pd.read_csv(summary_path)

    class_map_path = DEFAULT_MODEL_ROOT / "class_names.json"
    if class_map_path.exists():
        raw = json.loads(class_map_path.read_text(encoding="utf-8"))
        class_names = [raw[str(i)] for i in range(len(raw))]
    else:
        class_names = [f"Class_{i}" for i in range(20)]

    generate_all_visualizations(summary_df, class_names)


if __name__ == "__main__":
    main()
