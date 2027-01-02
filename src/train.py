"""Train a 1D CNN on the saved, patient-level ECG heartbeat dataset."""

from collections import Counter
import json
from pathlib import Path
import random
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from config import (
    AAMI_HEARTBEAT_MAPPING,
    MODEL_OUTPUT_DIR,
    PLOT_OUTPUT_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    REPORT_OUTPUT_DIR,
    TRAINING_BATCH_SIZE,
    TRAINING_EARLY_STOPPING_PATIENCE,
    TRAINING_LEARNING_RATE,
    TRAINING_MAX_EPOCHS,
    TRAINING_MIN_LEARNING_RATE,
    TRAINING_MODEL_NAME,
    TRAINING_REDUCE_LR_FACTOR,
    TRAINING_REDUCE_LR_PATIENCE,
)
from src.preprocessing import normalize_heartbeat_segments


SECOND_EXPERIMENT_MODEL_NAME = "ecg_1d_cnn_second_experiment.keras"
SECOND_EXPERIMENT_HISTORY_NAME = "training_history_second_experiment.json"
SECOND_EXPERIMENT_REPORT_NAME = "training_report_second_experiment.json"
SECOND_EXPERIMENT_MAX_CLASS_WEIGHT = 5.0


def set_reproducible_seed(seed: int = RANDOM_SEED) -> None:
    """Set fixed Python, NumPy and TensorFlow random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_training_and_validation_data(
    dataset_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load only training and validation arrays, leaving test arrays untouched."""
    with np.load(dataset_path, allow_pickle=False) as dataset:
        train_segments = dataset["X_training"]
        train_labels = dataset["y_training"]
        validation_segments = dataset["X_validation"]
        validation_labels = dataset["y_validation"]
        train_segments = np.asarray(train_segments, dtype=np.float32)
        train_labels = np.asarray(train_labels, dtype=np.int64)
        validation_segments = np.asarray(validation_segments, dtype=np.float32)
        validation_labels = np.asarray(validation_labels, dtype=np.int64)
    return train_segments, train_labels, validation_segments, validation_labels


def calculate_training_class_weights(
    labels: np.ndarray,
) -> tuple[dict[int, float], dict[str, int]]:
    """Calculate balanced weights from training labels only."""
    counts = Counter(int(label) for label in labels)
    class_names = tuple(AAMI_HEARTBEAT_MAPPING)
    class_count = len(class_names)
    weights = {
        class_index: float(len(labels) / (class_count * counts[class_index]))
        for class_index in range(class_count)
    }
    distributions = {
        class_name: counts[class_index]
        for class_index, class_name in enumerate(class_names)
    }
    return weights, distributions


def calculate_bounded_training_class_weights(
    labels: np.ndarray,
    maximum_weight: float = SECOND_EXPERIMENT_MAX_CLASS_WEIGHT,
) -> tuple[dict[int, float], dict[str, int]]:
    """Calculate square-root inverse-frequency weights capped at a fixed value."""
    counts = Counter(int(label) for label in labels)
    class_names = tuple(AAMI_HEARTBEAT_MAPPING)
    class_count = len(class_names)
    total_count = len(labels)
    weights = {
        class_index: float(
            min(
                np.sqrt(total_count / (class_count * counts[class_index]))
                ,
                maximum_weight,
            )
        )
        for class_index in range(class_count)
    }
    distributions = {
        class_name: counts[class_index]
        for class_index, class_name in enumerate(class_names)
    }
    return weights, distributions


class MacroF1ValidationCallback(keras.callbacks.Callback):
    """Calculate macro-F1 metrics on validation data at epoch end."""

    def __init__(self, validation_segments: np.ndarray, validation_labels: np.ndarray):
        super().__init__()
        self.validation_segments = validation_segments
        self.validation_labels = validation_labels
        self.class_count = len(AAMI_HEARTBEAT_MAPPING)

    def on_epoch_end(self, epoch: int, logs: dict[str, float] | None = None) -> None:
        logs = logs or {}
        probabilities = self.model.predict(
            self.validation_segments,
            batch_size=TRAINING_BATCH_SIZE,
            verbose=0,
        )
        predictions = np.argmax(probabilities, axis=1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.validation_labels,
            predictions,
            labels=range(self.class_count),
            zero_division=0,
        )
        logs["val_macro_precision"] = float(np.mean(precision))
        logs["val_macro_recall"] = float(np.mean(recall))
        logs["val_macro_f1"] = float(np.mean(f1))
        logs["val_accuracy"] = float(np.mean(predictions == self.validation_labels))


def build_cnn_model(input_length: int = 217, class_count: int = 5) -> keras.Model:
    """Build a compact 1D CNN for fixed-length ECG heartbeat windows."""
    inputs = keras.Input(shape=(input_length, 1), name="ecg_segment")
    x = keras.layers.Conv1D(32, 5, padding="same", activation="relu")(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPooling1D(2)(x)
    x = keras.layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPooling1D(2)(x)
    x = keras.layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dropout(0.35)(x)
    x = keras.layers.Dense(64, activation="relu")(x)
    x = keras.layers.Dropout(0.25)(x)
    outputs = keras.layers.Dense(class_count, activation="softmax", name="aami_class")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="ecg_1d_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=TRAINING_LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_plots(history: keras.callbacks.History, output_dir: Path) -> list[Path]:
    """Save loss and accuracy plots from training history."""
    output_dir.mkdir(parents=True, exist_ok=True)
    loss_path = output_dir / "training_loss.png"
    accuracy_path = output_dir / "training_accuracy.png"

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(history.history["loss"], label="Training loss")
    axis.plot(history.history["val_loss"], label="Validation loss")
    axis.set_title("1D CNN training and validation loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Sparse categorical crossentropy")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(loss_path, dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(history.history["accuracy"], label="Training accuracy")
    axis.plot(history.history["val_accuracy"], label="Validation accuracy")
    axis.set_title("1D CNN training and validation accuracy")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Accuracy")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(accuracy_path, dpi=150)
    plt.close(figure)
    return [loss_path, accuracy_path]


def save_second_experiment_plots(
    history: keras.callbacks.History,
    output_dir: Path,
) -> list[Path]:
    """Save clearly named diagnostic plots for the second experiment."""
    output_dir.mkdir(parents=True, exist_ok=True)
    loss_path = output_dir / "training_loss_second_experiment.png"
    accuracy_path = output_dir / "training_accuracy_second_experiment.png"
    macro_f1_path = output_dir / "training_macro_f1_second_experiment.png"

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(history.history["loss"], label="Training loss")
    axis.plot(history.history["val_loss"], label="Validation loss")
    axis.set_title("Second experiment: training and validation loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Sparse categorical crossentropy")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(loss_path, dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(history.history["accuracy"], label="Training accuracy")
    axis.plot(history.history["val_accuracy"], label="Validation accuracy")
    axis.set_title("Second experiment: training and validation accuracy")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Accuracy")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(accuracy_path, dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(history.history["val_macro_f1"], label="Validation macro F1")
    axis.set_title("Second experiment: validation macro F1")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Macro F1")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(macro_f1_path, dpi=150)
    plt.close(figure)
    return [loss_path, accuracy_path, macro_f1_path]


def save_validation_confusion_matrix(
    true_labels: np.ndarray,
    predictions: np.ndarray,
    output_path: Path,
) -> np.ndarray:
    """Save and return the validation confusion matrix."""
    class_names = tuple(AAMI_HEARTBEAT_MAPPING)
    matrix = confusion_matrix(
        true_labels,
        predictions,
        labels=range(len(class_names)),
    )
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(class_names)), class_names)
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("Predicted AAMI class")
    axis.set_ylabel("True AAMI class")
    axis.set_title("Second experiment: validation confusion matrix")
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
    return matrix


def run_second_training_experiment(
    dataset_path: Path = PROCESSED_DATA_DIR / "mitdb_aami.npz",
    model_dir: Path = MODEL_OUTPUT_DIR,
    plot_dir: Path = PLOT_OUTPUT_DIR,
    report_dir: Path = REPORT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run the controlled second experiment without changing the CNN architecture."""
    set_reproducible_seed()
    model_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    train_x, train_y, validation_x, validation_y = load_training_and_validation_data(
        dataset_path
    )
    if train_x.ndim != 2 or validation_x.ndim != 2:
        raise ValueError("Saved ECG segments must be two-dimensional")
    if train_x.shape[1] != 217 or validation_x.shape[1] != 217:
        raise ValueError("Expected 217-sample heartbeat windows")
    if len(train_x) != len(train_y) or len(validation_x) != len(validation_y):
        raise ValueError("Segment and label counts do not match")

    train_x = normalize_heartbeat_segments(train_x)
    validation_x = normalize_heartbeat_segments(validation_x)
    train_x = train_x[..., np.newaxis]
    validation_x = validation_x[..., np.newaxis]
    class_weights, training_distribution = calculate_bounded_training_class_weights(
        train_y
    )

    model = build_cnn_model(input_length=train_x.shape[1])
    model_path = model_dir / SECOND_EXPERIMENT_MODEL_NAME
    macro_f1_callback = MacroF1ValidationCallback(validation_x, validation_y)
    callbacks = [
        macro_f1_callback,
        keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=TRAINING_EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_macro_f1",
            mode="max",
            factor=TRAINING_REDUCE_LR_FACTOR,
            patience=TRAINING_REDUCE_LR_PATIENCE,
            min_lr=TRAINING_MIN_LEARNING_RATE,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_x,
        train_y,
        validation_data=(validation_x, validation_y),
        epochs=TRAINING_MAX_EPOCHS,
        batch_size=TRAINING_BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )

    history_path = report_dir / SECOND_EXPERIMENT_HISTORY_NAME
    history_payload = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")
    plot_paths = save_second_experiment_plots(history, plot_dir)

    loaded_model = keras.models.load_model(model_path)
    probabilities = loaded_model.predict(validation_x, batch_size=128, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        validation_y,
        predictions,
        labels=range(len(AAMI_HEARTBEAT_MAPPING)),
        zero_division=0,
    )
    confusion_path = plot_dir / "validation_confusion_matrix_second_experiment.png"
    confusion = save_validation_confusion_matrix(
        validation_y,
        predictions,
        confusion_path,
    )

    original_diagnostic_path = report_dir / "validation_diagnostic_report.json"
    original_diagnostic = (
        json.loads(original_diagnostic_path.read_text(encoding="utf-8"))
        if original_diagnostic_path.is_file()
        else {}
    )
    class_names = tuple(AAMI_HEARTBEAT_MAPPING)
    per_class = {
        class_name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "predicted_count": int(np.sum(predictions == index)),
        }
        for index, class_name in enumerate(class_names)
    }
    metrics = {
        "accuracy": float(np.mean(predictions == validation_y)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
    }
    original_per_class = original_diagnostic.get("per_class", {})
    comparison = {
        "original_validation_accuracy": original_diagnostic.get(
            "validation_accuracy"
        ),
        "second_validation_accuracy": metrics["accuracy"],
        "original_macro_precision": original_diagnostic.get("macro_precision"),
        "second_macro_precision": metrics["macro_precision"],
        "original_macro_recall": original_diagnostic.get("macro_recall"),
        "second_macro_recall": metrics["macro_recall"],
        "original_macro_f1": original_diagnostic.get("macro_f1"),
        "second_macro_f1": metrics["macro_f1"],
        "per_class_f1": {
            class_name: {
                "original": original_per_class.get(class_name, {}).get("f1"),
                "second": per_class[class_name]["f1"],
            }
            for class_name in class_names
        },
    }

    report = {
        "experiment": "controlled_second_training",
        "dataset": "MIT-BIH Arrhythmia Database 1.0.0",
        "dataset_path": str(dataset_path),
        "test_set_used": False,
        "model_path": str(model_path),
        "model_load_verified": loaded_model is not None,
        "architecture_changed": False,
        "input_shape": [217, 1],
        "class_names": list(class_names),
        "class_index": {
            name: index for index, name in enumerate(class_names)
        },
        "training_distribution": training_distribution,
        "class_weights": {
            str(index): weight for index, weight in class_weights.items()
        },
        "class_weight_strategy": {
            "formula": "min(sqrt(total / (number_of_classes * class_count)), 5.0)",
            "maximum_weight": SECOND_EXPERIMENT_MAX_CLASS_WEIGHT,
            "rationale": "Square-root inverse-frequency scaling is bounded to avoid extreme influence from the 8-sample Q class.",
        },
        "normalization": {
            "method": "per-heartbeat z-score",
            "formula": "(segment - segment_mean) / segment_std",
            "near_zero_std_epsilon": 1e-8,
            "near_zero_std_fallback": "divide by 1.0",
            "training_and_validation_applied_identically": True,
            "inference_function": "src.preprocessing.normalize_heartbeat_segments",
        },
        "training_configuration": {
            "random_seed": RANDOM_SEED,
            "batch_size": TRAINING_BATCH_SIZE,
            "max_epochs": TRAINING_MAX_EPOCHS,
            "epochs_completed": len(history.history["loss"]),
            "early_stopping_monitor": "val_macro_f1",
            "early_stopping_mode": "max",
            "early_stopping_patience": TRAINING_EARLY_STOPPING_PATIENCE,
            "reduce_lr_monitor": "val_macro_f1",
            "reduce_lr_mode": "max",
            "reduce_lr_patience": TRAINING_REDUCE_LR_PATIENCE,
            "reduce_lr_factor": TRAINING_REDUCE_LR_FACTOR,
            "minimum_learning_rate": TRAINING_MIN_LEARNING_RATE,
            "initial_learning_rate": TRAINING_LEARNING_RATE,
            "optimizer": "Adam",
            "loss": "sparse_categorical_crossentropy",
            "primary_model_selection_metric": "val_macro_f1",
            "accuracy_is_secondary": True,
            "test_set_used_for_training_or_selection": False,
        },
        "architecture": json.loads(model.to_json()),
        "history_path": str(history_path),
        "plot_paths": [str(path) for path in plot_paths],
        "validation_confusion_matrix_path": str(confusion_path),
        "validation_confusion_matrix": confusion.tolist(),
        "validation_metrics": metrics,
        "per_class_metrics": per_class,
        "comparison_with_original": comparison,
        "limitations": [
            "Validation contains zero Q samples, so no Q-class performance claim is made.",
            "The 8-sample training Q class remains extremely sparse.",
            "Test-set evaluation was not performed.",
        ],
    }
    report_path = report_dir / SECOND_EXPERIMENT_REPORT_NAME
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_training(
    dataset_path: Path = PROCESSED_DATA_DIR / "mitdb_aami.npz",
    model_dir: Path = MODEL_OUTPUT_DIR,
    plot_dir: Path = PLOT_OUTPUT_DIR,
    report_dir: Path = REPORT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Train and save the 1D CNN using only training and validation arrays."""
    set_reproducible_seed()
    model_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    train_x, train_y, validation_x, validation_y = load_training_and_validation_data(dataset_path)
    if train_x.ndim != 2 or validation_x.ndim != 2:
        raise ValueError("Saved ECG segments must be two-dimensional")
    if train_x.shape[1] != 217 or validation_x.shape[1] != 217:
        raise ValueError(f"Expected 217-sample ECG windows, got {train_x.shape[1:]}")
    if len(train_x) != len(train_y) or len(validation_x) != len(validation_y):
        raise ValueError("Segment and label counts do not match")

    train_x = train_x[..., np.newaxis]
    validation_x = validation_x[..., np.newaxis]
    class_weights, training_distribution = calculate_training_class_weights(train_y)

    model = build_cnn_model(input_length=train_x.shape[1])
    model_path = model_dir / TRAINING_MODEL_NAME
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=TRAINING_EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=TRAINING_REDUCE_LR_FACTOR,
            patience=TRAINING_REDUCE_LR_PATIENCE,
            min_lr=TRAINING_MIN_LEARNING_RATE,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_x,
        train_y,
        validation_data=(validation_x, validation_y),
        epochs=TRAINING_MAX_EPOCHS,
        batch_size=TRAINING_BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )

    history_path = report_dir / "training_history.json"
    history_payload = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")
    plot_paths = save_training_plots(history, plot_dir)

    loaded_model = keras.models.load_model(model_path)
    architecture = json.loads(model.to_json())
    report = {
        "dataset": "MIT-BIH Arrhythmia Database 1.0.0",
        "dataset_path": str(dataset_path),
        "test_set_used": False,
        "model_path": str(model_path),
        "model_load_verified": loaded_model is not None,
        "input_shape": [217, 1],
        "class_names": list(AAMI_HEARTBEAT_MAPPING),
        "class_index": {
            name: index for index, name in enumerate(AAMI_HEARTBEAT_MAPPING)
        },
        "training_distribution": training_distribution,
        "class_weights": {
            str(index): weight for index, weight in class_weights.items()
        },
        "training_configuration": {
            "random_seed": RANDOM_SEED,
            "batch_size": TRAINING_BATCH_SIZE,
            "max_epochs": TRAINING_MAX_EPOCHS,
            "epochs_completed": len(history.history["loss"]),
            "early_stopping_patience": TRAINING_EARLY_STOPPING_PATIENCE,
            "reduce_lr_patience": TRAINING_REDUCE_LR_PATIENCE,
            "reduce_lr_factor": TRAINING_REDUCE_LR_FACTOR,
            "minimum_learning_rate": TRAINING_MIN_LEARNING_RATE,
            "initial_learning_rate": TRAINING_LEARNING_RATE,
            "optimizer": "Adam",
            "loss": "sparse_categorical_crossentropy",
            "shuffle": True,
            "test_set_used_for_training_or_selection": False,
        },
        "architecture": architecture,
        "final_training_metrics": {
            key: float(values[-1]) for key, values in history.history.items()
        },
        "best_validation_metrics": {
            "val_loss": float(min(history.history["val_loss"])),
            "val_accuracy": float(max(history.history["val_accuracy"])),
        },
        "history_path": str(history_path),
        "plot_paths": [str(path) for path in plot_paths],
        "limitations": [
            "Training Q count is 8, and validation Q count is 0.",
            "Q-class learning cannot be considered reliable from this training run.",
            "Test-set evaluation was not performed.",
        ],
    }
    report_path = report_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """Run Milestone 4 training."""
    report = run_training()
    print(json.dumps(report, indent=2))


def main_second_experiment() -> None:
    """Run the controlled second training experiment."""
    report = run_second_training_experiment()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
