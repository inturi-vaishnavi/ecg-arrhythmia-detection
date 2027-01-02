"""Perform final, read-only evaluation of the selected ECG CNN."""

from collections import Counter
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow import keras

from config import (
    AAMI_HEARTBEAT_MAPPING,
    MODEL_OUTPUT_DIR,
    PLOT_OUTPUT_DIR,
    PROCESSED_DATA_DIR,
    REPORT_OUTPUT_DIR,
)
from src.preprocessing import normalize_heartbeat_segments


SELECTED_MODEL_NAME = "ecg_1d_cnn_second_experiment.keras"
FINAL_REPORT_NAME = "final_evaluation_second_experiment.json"
FINAL_CLASSIFICATION_REPORT_NAME = "final_classification_report_second_experiment.txt"
FINAL_CONFUSION_MATRIX_NAME = "final_confusion_matrix_second_experiment.png"


def load_test_data(dataset_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load only the untouched test arrays from the processed NPZ."""
    with np.load(dataset_path, allow_pickle=False) as dataset:
        test_segments = np.asarray(dataset["X_testing"], dtype=np.float32)
        test_labels = np.asarray(dataset["y_testing"], dtype=np.int64)
    return test_segments, test_labels


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    """Save a labeled test confusion matrix."""
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(class_names)), class_names)
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("Predicted AAMI class")
    axis.set_ylabel("True AAMI class")
    axis.set_title("Final test confusion matrix")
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


def run_final_evaluation(
    dataset_path: Path = PROCESSED_DATA_DIR / "mitdb_aami.npz",
    model_path: Path = MODEL_OUTPUT_DIR / SELECTED_MODEL_NAME,
    plot_dir: Path = PLOT_OUTPUT_DIR,
    report_dir: Path = REPORT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Evaluate the selected model once on the untouched test dataset."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    test_segments, test_labels = load_test_data(dataset_path)
    if test_segments.ndim != 2 or test_segments.shape[1] != 217:
        raise ValueError(f"Unexpected test segment shape: {test_segments.shape}")
    if len(test_segments) != len(test_labels):
        raise ValueError("Test segment and label counts do not match")

    model = keras.models.load_model(model_path)
    normalized_test = normalize_heartbeat_segments(test_segments)
    probabilities = model.predict(
        normalized_test[..., np.newaxis],
        batch_size=128,
        verbose=0,
    )
    predictions = np.argmax(probabilities, axis=1)
    class_names = list(AAMI_HEARTBEAT_MAPPING)

    accuracy = float(accuracy_score(test_labels, predictions))
    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            test_labels,
            predictions,
            labels=range(len(class_names)),
            average="macro",
            zero_division=0,
        )
    )
    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            test_labels,
            predictions,
            labels=range(len(class_names)),
            average="weighted",
            zero_division=0,
        )
    )
    per_precision, per_recall, per_f1, support = (
        precision_recall_fscore_support(
            test_labels,
            predictions,
            labels=range(len(class_names)),
            zero_division=0,
        )
    )
    matrix = confusion_matrix(
        test_labels,
        predictions,
        labels=range(len(class_names)),
    )
    predicted_counts = Counter(int(label) for label in predictions)

    confusion_path = plot_dir / FINAL_CONFUSION_MATRIX_NAME
    plot_confusion_matrix(matrix, class_names, confusion_path)

    report_text = classification_report(
        test_labels,
        predictions,
        labels=range(len(class_names)),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    classification_report_path = report_dir / FINAL_CLASSIFICATION_REPORT_NAME
    classification_report_path.write_text(report_text, encoding="utf-8")

    second_experiment_report_path = (
        report_dir / "training_report_second_experiment.json"
    )
    second_experiment_report = (
        json.loads(second_experiment_report_path.read_text(encoding="utf-8"))
        if second_experiment_report_path.is_file()
        else {}
    )
    validation_metrics = second_experiment_report.get("validation_metrics", {})

    report: dict[str, Any] = {
        "evaluation": "final_test_evaluation",
        "selected_model": str(model_path),
        "model_load_verified": model is not None,
        "dataset_path": str(dataset_path),
        "test_set_used_only_for_final_evaluation": True,
        "test_set_used_during_training_or_selection": False,
        "normalization": {
            "method": "per-heartbeat z-score",
            "formula": "(segment - segment_mean) / segment_std",
            "near_zero_std_epsilon": 1e-8,
            "near_zero_std_fallback": "divide by 1.0",
            "source": "src.preprocessing.normalize_heartbeat_segments",
        },
        "test_shape": list(test_segments.shape),
        "test_label_shape": list(test_labels.shape),
        "class_names": class_names,
        "class_index": {
            name: index for index, name in enumerate(class_names)
        },
        "overall_accuracy": accuracy,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "per_class": {
            class_name: {
                "precision": float(per_precision[index]),
                "recall": float(per_recall[index]),
                "f1": float(per_f1[index]),
                "support": int(support[index]),
                "predicted_count": int(predicted_counts[index]),
            }
            for index, class_name in enumerate(class_names)
        },
        "confusion_matrix": matrix.tolist(),
        "comparison_with_second_experiment_validation": {
            "validation_accuracy": validation_metrics.get("accuracy"),
            "test_accuracy": accuracy,
            "validation_macro_precision": validation_metrics.get(
                "macro_precision"
            ),
            "test_macro_precision": float(macro_precision),
            "validation_macro_recall": validation_metrics.get("macro_recall"),
            "test_macro_recall": float(macro_recall),
            "validation_macro_f1": validation_metrics.get("macro_f1"),
            "test_macro_f1": float(macro_f1),
        },
        "limitations": [
            "F has very limited test support and cannot support strong conclusions.",
            "Q has only 7 test samples, and no validation Q support exists.",
            "No test-set results were used to tune the model or class weights.",
        ],
        "confusion_matrix_plot": str(confusion_path),
        "classification_report": str(classification_report_path),
    }
    report_path = report_dir / FINAL_REPORT_NAME
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """Run final test-set evaluation."""
    report = run_final_evaluation()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
