"""Evaluate and compare EfficientNetB0, MobileNetV2, and Custom CNN on AvianVision.

Measures accuracy, precision, recall, F1-score, confusion matrices, model size,
parameter counts, and inference latency on the committed validation or test split.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import tensorflow as tf

from data_pipeline import load_datasets


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "models"
REPORT_ROOT = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and candidate checkpoints for an evaluated architecture."""

    key: str
    display_name: str
    candidate_paths: Tuple[Path, ...]
    history_paths: Tuple[Path, ...]
    training_meta_path: Optional[Path] = None


MODEL_SPECS: Dict[str, ModelSpec] = {
    "efficientnet": ModelSpec(
        key="efficientnet",
        display_name="EfficientNetB0",
        candidate_paths=(
            MODEL_ROOT / "efficientnet_finetuned_best.keras",
            MODEL_ROOT / "efficientnet_best.keras",
        ),
        history_paths=(MODEL_ROOT / "efficientnet_history.csv",),
    ),
    "mobilenetv2": ModelSpec(
        key="mobilenetv2",
        display_name="MobileNetV2",
        candidate_paths=(
            MODEL_ROOT / "mobilenetv2_finetuned_best.keras",
            MODEL_ROOT / "mobilenetv2_frozen_best.keras",
        ),
        history_paths=(
            MODEL_ROOT / "mobilenetv2_frozen_history.csv",
            MODEL_ROOT / "mobilenetv2_finetuned_history.csv",
        ),
        training_meta_path=MODEL_ROOT / "mobilenetv2_training_meta.json",
    ),
    "custom_cnn": ModelSpec(
        key="custom_cnn",
        display_name="Custom CNN",
        candidate_paths=(MODEL_ROOT / "custom_cnn_best.keras",),
        history_paths=(MODEL_ROOT / "custom_cnn_history.csv",),
        training_meta_path=MODEL_ROOT / "custom_cnn_training_meta.json",
    ),
}


def resolve_checkpoint(spec: ModelSpec) -> Path:
    """Return the highest-priority existing checkpoint for a model."""
    for path in spec.candidate_paths:
        if path.exists() and path.stat().st_size > 0:
            return path
    tried = ", ".join(str(p.relative_to(PROJECT_ROOT)) for p in spec.candidate_paths)
    raise FileNotFoundError(
        f"No trained checkpoint found for {spec.display_name}. Checked: {tried}"
    )


def extract_labels_and_batches(
    dataset: tf.data.Dataset,
) -> Tuple[List[tf.Tensor], np.ndarray]:
    """Materialize batches once so every model is timed on identical tensors."""
    batches: List[tf.Tensor] = []
    labels: List[np.ndarray] = []
    for batch_images, batch_labels in dataset:
        batches.append(batch_images)
        labels.append(batch_labels.numpy())
    return batches, np.concatenate(labels, axis=0)


def measure_inference(
    model: tf.keras.Model,
    batches: Sequence[tf.Tensor],
    single_image_samples: int = 20,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run warmup + timed batch and single-image inference, returning probabilities."""
    # Warmup pass excludes graph tracing and backend initialization overhead.
    _ = model.predict(batches[0], verbose=0)

    batch_start = time.perf_counter()
    probabilities = [model.predict(batch, verbose=0) for batch in batches]
    total_batch_seconds = time.perf_counter() - batch_start

    all_probs = np.concatenate(probabilities, axis=0)
    num_images = len(all_probs)

    # Single-image latency reflects interactive dashboard / camera inference.
    sample_images = batches[0][:1]
    _ = model(sample_images, training=False)
    flat_images = tf.concat(list(batches), axis=0)
    probe_count = min(single_image_samples, int(flat_images.shape[0]))
    single_start = time.perf_counter()
    for idx in range(probe_count):
        _ = model(flat_images[idx : idx + 1], training=False)
    total_single_seconds = time.perf_counter() - single_start

    timing = {
        "total_batch_inference_seconds": round(total_batch_seconds, 4),
        "batch_ms_per_image": round((total_batch_seconds / num_images) * 1000.0, 3),
        "throughput_images_per_sec": round(num_images / total_batch_seconds, 2),
        "single_image_ms": round((total_single_seconds / probe_count) * 1000.0, 3),
    }
    return all_probs, timing


def _strip_quantization_config(obj: Any) -> Any:
    """Recursively remove 'quantization_config' keys added by newer Keras 3 releases."""
    if isinstance(obj, dict):
        return {
            k: _strip_quantization_config(v)
            for k, v in obj.items()
            if k != "quantization_config"
        }
    if isinstance(obj, list):
        return [_strip_quantization_config(item) for item in obj]
    return obj


def load_keras_compatible(checkpoint_path: Path) -> tf.keras.Model:
    """Load a .keras archive, stripping 'quantization_config' if saved by a newer Keras."""
    try:
        return tf.keras.models.load_model(checkpoint_path, compile=False)
    except (TypeError, ValueError) as exc:
        if "quantization_config" not in str(exc):
            raise

    with tempfile.TemporaryDirectory() as tmpdir:
        patched_path = Path(tmpdir) / checkpoint_path.name
        with zipfile.ZipFile(checkpoint_path, "r") as src_zip, zipfile.ZipFile(
            patched_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as dst_zip:
            for item in src_zip.infolist():
                data = src_zip.read(item.filename)
                if item.filename == "config.json":
                    parsed = json.loads(data.decode("utf-8"))
                    cleaned = _strip_quantization_config(parsed)
                    data = json.dumps(cleaned).encode("utf-8")
                dst_zip.writestr(item, data)
        return tf.keras.models.load_model(patched_path, compile=False)


def evaluate_model(
    spec: ModelSpec,
    batches: Sequence[tf.Tensor],
    y_true: np.ndarray,
    class_names: List[str],
) -> Tuple[Dict[str, object], np.ndarray, pd.DataFrame]:
    """Evaluate a single trained model checkpoint and return metrics, CM, and per-class report."""
    checkpoint_path = resolve_checkpoint(spec)
    model = load_keras_compatible(checkpoint_path)

    probs, timing = measure_inference(model, batches)
    y_pred = np.argmax(probs, axis=1)

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    total_params = int(model.count_params())
    trainable_params = int(
        sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    )
    model_size_mb = round(checkpoint_path.stat().st_size / (1024.0 * 1024.0), 3)

    training_seconds: Optional[float] = None
    if spec.training_meta_path and spec.training_meta_path.exists():
        meta = json.loads(spec.training_meta_path.read_text(encoding="utf-8"))
        training_seconds = meta.get("total_training_seconds")

    metrics: Dict[str, object] = {
        "model_key": spec.key,
        "architecture": spec.display_name,
        "checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "num_samples": int(len(y_true)),
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "model_size_mb": model_size_mb,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "training_seconds": training_seconds,
        **timing,
    }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class_df = pd.DataFrame(report_dict).transpose()
    return metrics, cm, per_class_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare EfficientNetB0, MobileNetV2, and Custom CNN on AvianVision."
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="test",
        help="Dataset split to evaluate (use 'validation' during tuning; 'test' for final comparison).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(MODEL_SPECS.keys()),
        default=list(MODEL_SPECS.keys()),
        help="Subset of models to evaluate.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip generating comparative visualization figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    bundle = load_datasets()
    dataset = bundle.validation if args.split == "validation" else bundle.test
    class_names = [bundle.index_to_class[i] for i in range(len(bundle.index_to_class))]

    print(f"Loading '{args.split}' split batches...")
    batches, y_true = extract_labels_and_batches(dataset)
    print(f"Evaluated dataset size: {len(y_true)} images across {len(class_names)} classes.")

    results: List[Dict[str, object]] = []
    for model_key in args.models:
        spec = MODEL_SPECS[model_key]
        print(f"\nEvaluating {spec.display_name}...")
        metrics, cm, per_class_df = evaluate_model(spec, batches, y_true, class_names)
        results.append(metrics)

        cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
        cm_df.to_csv(REPORT_ROOT / f"confusion_matrix_{model_key}.csv")
        per_class_df.to_csv(REPORT_ROOT / f"classification_report_{model_key}.csv")

        print(
            f"  Accuracy: {metrics['accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f} | "
            f"Size: {metrics['model_size_mb']} MB | Batch Latency: {metrics['batch_ms_per_image']} ms/img"
        )

    summary_df = pd.DataFrame(results)
    summary_df.to_csv(REPORT_ROOT / "comparison_summary.csv", index=False)
    (REPORT_ROOT / "comparison_metrics.json").write_text(
        json.dumps({"split": args.split, "models": results}, indent=2),
        encoding="utf-8",
    )

    print("\n=== Comparative Summary ===")
    display_cols = [
        "architecture",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "model_size_mb",
        "total_params",
        "batch_ms_per_image",
        "single_image_ms",
    ]
    print(summary_df[display_cols].to_string(index=False))
    print(f"\nSaved metrics to {REPORT_ROOT / 'comparison_summary.csv'} and comparison_metrics.json")

    if not args.skip_plots:
        from visualize_comparison import generate_all_visualizations

        generate_all_visualizations(
            summary_df=summary_df,
            class_names=class_names,
            report_root=REPORT_ROOT,
            model_root=MODEL_ROOT,
        )


if __name__ == "__main__":
    main()
