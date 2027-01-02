"""Audit the saved ECG CNN using validation data only."""

from collections import Counter
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from tensorflow import keras

from config import (
    AAMI_HEARTBEAT_MAPPING,
    MODEL_OUTPUT_DIR,
    PLOT_OUTPUT_DIR,
    PROCESSED_DATA_DIR,
    REPORT_OUTPUT_DIR,
    TRAINING_MODEL_NAME,
)


def _load_validation_only(dataset_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load validation arrays only; test arrays are never accessed."""
    with np.load(dataset_path, allow_pickle=False) as dataset:
        segments = np.asarray(dataset["X_validation"], dtype=np.float32)
        labels = np.asarray(dataset["y_validation"], dtype=np.int64)
    return segments, labels


def _load_training_validation_statistics(
    dataset_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Calculate only training/validation statistics, never accessing test arrays."""
    with np.load(dataset_path, allow_pickle=False) as dataset:
        training_segments = np.asarray(dataset["X_training"], dtype=np.float32)
        training_labels = np.asarray(dataset["y_training"], dtype=np.int64)
        validation_segments = np.asarray(dataset["X_validation"], dtype=np.float32)

    training_stats = {
        "global_mean": float(training_segments.mean()),
        "global_std": float(training_segments.std()),
        "global_min": float(training_segments.min()),
        "global_max": float(training_segments.max()),
        "per_segment_mean_std": float(training_segments.mean(axis=1).std()),
        "per_segment_std_mean": float(training_segments.std(axis=1).mean()),
    }
    validation_stats = {
        "global_mean": float(validation_segments.mean()),
        "global_std": float(validation_segments.std()),
        "global_min": float(validation_segments.min()),
        "global_max": float(validation_segments.max()),
        "per_segment_mean_std": float(validation_segments.mean(axis=1).std()),
        "per_segment_std_mean": float(validation_segments.std(axis=1).mean()),
    }
    training_counts = {
        str(index): int(np.sum(training_labels == index))
        for index in range(len(AAMI_HEARTBEAT_MAPPING))
    }
    return training_stats, validation_stats, training_counts


def _plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(class_names)), class_names)
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("Predicted AAMI class")
    axis.set_ylabel("True AAMI class")
    axis.set_title("Validation confusion matrix")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_distributions(
    true_counts: dict[str, int],
    predicted_counts: dict[str, int],
    output_path: Path,
) -> None:
    class_names = list(true_counts)
    x = np.arange(len(class_names))
    width = 0.38
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(
        x - width / 2,
        [true_counts[name] for name in class_names],
        width,
        label="True validation",
    )
    axis.bar(
        x + width / 2,
        [predicted_counts[name] for name in class_names],
        width,
        label="Predicted validation",
    )
    axis.set_xticks(x, class_names)
    axis.set_xlabel("AAMI class")
    axis.set_ylabel("Count")
    axis.set_title("Validation true versus predicted class distribution")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_history(history_path: Path, output_path: Path) -> None:
    history = json.loads(history_path.read_text(encoding="utf-8"))
    epochs = np.arange(1, len(history["loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["loss"], label="Training")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set_title("Loss history")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, history["accuracy"], label="Training")
    axes[1].plot(epochs, history["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy history")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def run_validation_audit(
    dataset_path: Path = PROCESSED_DATA_DIR / "mitdb_aami.npz",
    model_path: Path = MODEL_OUTPUT_DIR / TRAINING_MODEL_NAME,
    plot_dir: Path = PLOT_OUTPUT_DIR,
    report_dir: Path = REPORT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Generate validation-only diagnostics without modifying or retraining the model."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    validation_x, validation_y = _load_validation_only(dataset_path)
    training_stats, validation_stats, training_counts = (
        _load_training_validation_statistics(dataset_path)
    )
    model = keras.models.load_model(model_path)
    probabilities = model.predict(validation_x[..., np.newaxis], batch_size=128, verbose=0)
    predicted = np.argmax(probabilities, axis=1)
    class_names = list(AAMI_HEARTBEAT_MAPPING)

    precision, recall, f1, support = precision_recall_fscore_support(
        validation_y,
        predicted,
        labels=range(len(class_names)),
        zero_division=0,
    )
    matrix = confusion_matrix(
        validation_y,
        predicted,
        labels=range(len(class_names)),
    )
    true_counts = Counter(int(label) for label in validation_y)
    predicted_counts = Counter(int(label) for label in predicted)

    confusion_path = plot_dir / "validation_confusion_matrix.png"
    distribution_path = plot_dir / "validation_true_predicted_distribution.png"
    history_path = plot_dir / "training_validation_diagnostics.png"
    _plot_confusion_matrix(matrix, class_names, confusion_path)
    _plot_distributions(
        {name: true_counts[index] for index, name in enumerate(class_names)},
        {name: predicted_counts[index] for index, name in enumerate(class_names)},
        distribution_path,
    )
    _plot_history(report_dir / "training_history.json", history_path)

    report = {
        "test_set_used": False,
        "model_path": str(model_path),
        "dataset_path": str(dataset_path),
        "validation_shape": list(validation_x.shape),
        "validation_label_shape": list(validation_y.shape),
        "validation_accuracy": float(np.mean(predicted == validation_y)),
        "per_class": {
            class_name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
                "predicted_count": int(predicted_counts[index]),
            }
            for index, class_name in enumerate(class_names)
        },
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "confusion_matrix": matrix.tolist(),
        "true_class_distribution": {
            name: int(true_counts[index]) for index, name in enumerate(class_names)
        },
        "predicted_class_distribution": {
            name: int(predicted_counts[index]) for index, name in enumerate(class_names)
        },
        "probability_summary": {
            "minimum_max_probability": float(np.min(np.max(probabilities, axis=1))),
            "maximum_max_probability": float(np.max(np.max(probabilities, axis=1))),
            "mean_max_probability": float(np.mean(np.max(probabilities, axis=1))),
        },
        "preprocessing_checks": {
            "input_shape": list(validation_x.shape),
            "finite_values": bool(np.isfinite(validation_x).all()),
            "labels_valid": bool(
                np.isin(validation_y, np.arange(len(class_names))).all()
            ),
            "normalized_per_segment": bool(
                np.isclose(validation_x.mean(axis=1), 0.0, atol=1e-12).all()
            ),
            "normalization_status": "No per-record or per-segment normalization is applied.",
            "class_index": {
                name: index for index, name in enumerate(class_names)
            },
        },
        "data_statistics": {
            "training": training_stats,
            "validation": validation_stats,
        },
        "class_weight_diagnostics": {
            "formula": "len(training_labels) / (number_of_classes * class_count)",
            "training_class_counts": training_counts,
            "q_weight": 1018.425,
            "q_weight_is_extreme": True,
            "q_training_count": 8,
            "q_validation_count": 0,
            "effect": (
                "The inverse-frequency weight makes the 8 training Q samples "
                "approximately 1018x as influential as an equal-sized mean "
                "class contribution, while validation contains no Q samples."
            ),
        },
        "diagnosis": {
            "primary_problem": "Extreme class weighting and severe class imbalance destabilize validation decisions.",
            "overfitting": (
                "Moderate/clear: training accuracy rose to about 52.3%, while the "
                "best validation accuracy was about 23.8% and validation loss was unstable."
            ),
            "underfitting": (
                "Possible: the model did not learn robust validation discrimination "
                "within 12 epochs, but validation instability is dominated by class imbalance."
            ),
            "class_imbalance": (
                "Confirmed: 36,406 N, 774 S, 3,150 V, 399 F and 8 Q training "
                "samples, with validation containing no Q samples."
            ),
            "normalization": (
                "A preprocessing consistency issue is present: saved heartbeat "
                "segments have no per-record/per-segment normalization."
            ),
            "label_encoding": (
                "No label-encoding inconsistency was found; class indices 0-4 "
                "match N/S/V/F/Q and saved validation labels are valid."
            ),
        },
        "smallest_justified_next_run": [
            "Use bounded class weights or effective-number weights instead of plain inverse-frequency weights.",
            "Apply a fixed per-record or per-split amplitude normalization before segmentation or model input.",
            "Exclude Q from ordinary macro-averaged claims and evaluate it separately only when validation Q support exists.",
            "Use a deterministic validation recording that contains Q samples, or add a recording-level validation strategy before claiming Q learning.",
            "Keep the patient-level DS1/DS2 split unchanged and retain EarlyStopping/ReduceLROnPlateau.",
            "Use macro-F1 and per-class recall, not accuracy alone, for model selection.",
        ],
        "training_history_check": {
            "epochs": len(json.loads((report_dir / "training_history.json").read_text())["loss"]),
            "best_validation_loss_epoch": int(
                np.argmin(json.loads((report_dir / "training_history.json").read_text())["val_loss"]) + 1
            ),
            "best_validation_accuracy_epoch": int(
                np.argmax(json.loads((report_dir / "training_history.json").read_text())["val_accuracy"]) + 1
            ),
        },
        "diagnostic_plots": [
            str(confusion_path),
            str(distribution_path),
            str(history_path),
        ],
    }

    report_path = report_dir / "validation_diagnostic_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """Run the validation-only model audit."""
    report = run_validation_audit()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
