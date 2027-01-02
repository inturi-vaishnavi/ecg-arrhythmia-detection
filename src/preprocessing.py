"""Preprocess ECG signals and create AAMI-labeled heartbeat segments."""

from collections import Counter
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

from config import (
    AAMI_HEARTBEAT_MAPPING,
    DATASET_LOCATION,
    DS1_RECORDS,
    DS2_RECORDS,
    ECG_FALLBACK_CHANNEL,
    ECG_FILTER_HIGH_HZ,
    ECG_FILTER_LOW_HZ,
    ECG_FILTER_ORDER,
    ECG_PRIMARY_CHANNEL,
    HEARTBEAT_AFTER_SECONDS,
    HEARTBEAT_BEFORE_SECONDS,
    PLOT_OUTPUT_DIR,
    PROCESSED_DATA_DIR,
    VALIDATION_RECORDS,
)
from src.data_loader import load_recording


def normalize_heartbeat_segments(
    segments: np.ndarray,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Standardize each heartbeat independently with a safe near-zero fallback.

    This function is shared by training and inference so both use identical
    per-heartbeat normalization.
    """
    segment_array = np.asarray(segments, dtype=np.float32)
    if segment_array.ndim == 1:
        segment_array = segment_array[np.newaxis, :]
    if segment_array.ndim != 2:
        raise ValueError("Heartbeat normalization expects a 2D segment array")

    mean = segment_array.mean(axis=1, keepdims=True)
    standard_deviation = segment_array.std(axis=1, keepdims=True)
    safe_standard_deviation = np.where(
        standard_deviation > epsilon,
        standard_deviation,
        1.0,
    )
    normalized = (segment_array - mean) / safe_standard_deviation
    return normalized.astype(np.float32, copy=False)


def symbol_to_aami_mapping() -> dict[str, str]:
    """Create a single-symbol-to-AAMI mapping from the configured groups."""
    mapping: dict[str, str] = {}
    for aami_class, symbols in AAMI_HEARTBEAT_MAPPING.items():
        for symbol in symbols:
            mapping[symbol] = aami_class
    return mapping


def select_ecg_channel(recording: dict[str, Any]) -> tuple[int, str]:
    """Select MLII, then V5, then the first available channel."""
    channel_names = list(recording["channel_names"])
    if ECG_PRIMARY_CHANNEL in channel_names:
        channel_index = channel_names.index(ECG_PRIMARY_CHANNEL)
        return channel_index, ECG_PRIMARY_CHANNEL
    if ECG_FALLBACK_CHANNEL in channel_names:
        channel_index = channel_names.index(ECG_FALLBACK_CHANNEL)
        return channel_index, ECG_FALLBACK_CHANNEL
    if channel_names:
        return 0, channel_names[0]
    raise ValueError(f"Recording {recording['record_name']} has no ECG channels")


def filter_ecg_signal(
    signal: np.ndarray,
    sampling_frequency: float,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter safely."""
    signal_array = np.asarray(signal, dtype=np.float64)
    if signal_array.ndim != 1:
        raise ValueError("Filtering expects a one-dimensional ECG channel")
    if signal_array.size == 0:
        return signal_array.copy()

    nyquist = sampling_frequency / 2.0
    low_hz = min(ECG_FILTER_LOW_HZ, nyquist * 0.99)
    high_hz = min(ECG_FILTER_HIGH_HZ, nyquist * 0.99)
    if low_hz <= 0 or high_hz <= low_hz:
        return signal_array.copy()

    try:
        sos = butter(
            ECG_FILTER_ORDER,
            [low_hz, high_hz],
            btype="bandpass",
            fs=sampling_frequency,
            output="sos",
        )
        # sosfiltfilt requires enough samples for its automatic padding.
        minimum_samples = 3 * (2 * len(sos) + 1)
        if signal_array.size < minimum_samples:
            return signal_array.copy()
        return sosfiltfilt(sos, signal_array)
    except (ValueError, RuntimeError):
        return signal_array.copy()


def heartbeat_window_sizes(sampling_frequency: float) -> tuple[int, int, int]:
    """Calculate before/after sample counts and total fixed window length."""
    before = int(round(HEARTBEAT_BEFORE_SECONDS * sampling_frequency))
    after = int(round(HEARTBEAT_AFTER_SECONDS * sampling_frequency))
    return before, after, before + after + 1


def extract_heartbeat_segments(
    recording: dict[str, Any],
    filtered_signal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], Counter]:
    """Extract fixed reference-annotated heartbeat windows.

    Returns segments, AAMI integer labels, skip reasons, and excluded symbols.
    """
    signal = np.asarray(filtered_signal)
    annotation = recording["annotation"]
    sampling_frequency = float(recording["sampling_frequency"])
    before, after, window_length = heartbeat_window_sizes(sampling_frequency)
    mapping = symbol_to_aami_mapping()
    class_names = tuple(AAMI_HEARTBEAT_MAPPING)
    class_to_index = {name: index for index, name in enumerate(class_names)}

    segments: list[np.ndarray] = []
    labels: list[int] = []
    skipped = Counter()
    excluded = Counter()

    for sample, symbol in zip(annotation.sample, annotation.symbol):
        if symbol not in mapping:
            excluded[symbol] += 1
            continue
        start = int(sample) - before
        end = int(sample) + after + 1
        if start < 0:
            skipped["before_recording"] += 1
            continue
        if end > signal.shape[0]:
            skipped["after_recording"] += 1
            continue

        segment = signal[start:end]
        if segment.shape[0] != window_length:
            skipped["incorrect_window_length"] += 1
            continue
        segments.append(np.asarray(segment, dtype=np.float32))
        labels.append(class_to_index[mapping[symbol]])

    segments_array = (
        np.asarray(segments, dtype=np.float32)
        if segments
        else np.empty((0, window_length), dtype=np.float32)
    )
    labels_array = np.asarray(labels, dtype=np.int64)
    return segments_array, labels_array, dict(skipped), excluded


def _validate_split(
    train_records: tuple[str, ...],
    validation_records: tuple[str, ...],
    test_records: tuple[str, ...],
) -> None:
    """Ensure configured recording-level splits are disjoint and complete."""
    train_set = set(train_records)
    validation_set = set(validation_records)
    test_set = set(test_records)
    if train_set & validation_set or train_set & test_set or validation_set & test_set:
        raise ValueError("Recording-level train/validation/test overlap detected")
    if not validation_set.issubset(set(DS1_RECORDS)):
        raise ValueError("Validation records must be a subset of DS1")
    if not train_set.issubset(set(DS1_RECORDS)):
        raise ValueError("Training records contain records outside DS1")
    if not test_set.issubset(set(DS2_RECORDS)):
        raise ValueError("Testing records contain records outside DS2")


def _split_recording_names() -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return deterministic DS1 train/validation and DS2 test records."""
    validation_records = tuple(VALIDATION_RECORDS)
    training_records = tuple(record for record in DS1_RECORDS if record not in validation_records)
    testing_records = tuple(DS2_RECORDS)
    _validate_split(training_records, validation_records, testing_records)
    return training_records, validation_records, testing_records


def _load_split(
    record_names: tuple[str, ...],
) -> tuple[list[tuple[str, np.ndarray, np.ndarray]], Counter, Counter, Counter, Counter]:
    """Load, filter and segment all recordings in one split."""
    split_segments: list[tuple[str, np.ndarray, np.ndarray]] = []
    skipped = Counter()
    excluded = Counter()
    channel_choices = Counter()
    raw_annotation_symbols = Counter()

    for record_name in record_names:
        recording = load_recording(DATASET_LOCATION / record_name)
        if recording is None:
            skipped[f"unreadable:{record_name}"] += 1
            continue
        raw_annotation_symbols.update(recording["annotation_symbols"])
        try:
            channel_index, channel_name = select_ecg_channel(recording)
            filtered = filter_ecg_signal(
                recording["signal"][:, channel_index],
                float(recording["sampling_frequency"]),
            )
            segments, labels, record_skipped, record_excluded = (
                extract_heartbeat_segments(recording, filtered)
            )
        except (IndexError, TypeError, ValueError) as exc:
            skipped[f"processing_error:{record_name}:{exc}"] += 1
            continue
        channel_choices[channel_name] += 1
        skipped.update(record_skipped)
        excluded.update(record_excluded)
        split_segments.append((record_name, segments, labels))

    return split_segments, skipped, excluded, channel_choices, raw_annotation_symbols


def _combine_split(
    loaded: list[tuple[str, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Combine recording arrays while preserving one final array per split."""
    segments = [item[1] for item in loaded if item[1].shape[0]]
    labels = [item[2] for item in loaded if item[2].shape[0]]
    combined_segments = np.concatenate(segments, axis=0) if segments else np.empty((0, 217))
    combined_labels = np.concatenate(labels, axis=0) if labels else np.empty((0,), dtype=np.int64)
    record_names = [item[0] for item in loaded]
    return combined_segments, combined_labels, record_names


def _class_distribution(labels: np.ndarray) -> dict[str, int]:
    """Count labels using the AAMI class order."""
    counts = Counter(int(label) for label in labels)
    return {
        aami_class: counts[index]
        for index, aami_class in enumerate(AAMI_HEARTBEAT_MAPPING)
    }


def _plot_original_vs_filtered(recording: dict[str, Any], output_dir: Path) -> Path:
    """Save a short original-versus-filtered ECG plot."""
    channel_index, channel_name = select_ecg_channel(recording)
    original = recording["signal"][:, channel_index]
    filtered = filter_ecg_signal(original, float(recording["sampling_frequency"]))
    seconds = min(10.0, len(original) / float(recording["sampling_frequency"]))
    samples = int(seconds * float(recording["sampling_frequency"]))
    time_axis = np.arange(samples) / float(recording["sampling_frequency"])

    path = output_dir / f"{recording['record_name']}_original_vs_filtered.png"
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(time_axis, original[:samples], label="Original", alpha=0.45, linewidth=0.8)
    axis.plot(time_axis, filtered[:samples], label="Zero-phase filtered", linewidth=1.0)
    axis.set_title(f"MIT-BIH {recording['record_name']} - {channel_name}")
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel("Amplitude")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _plot_segment_examples(
    segments: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
    sampling_frequency: float,
) -> Path:
    """Save one example heartbeat segment for every available AAMI class."""
    path = output_dir / "aami_segment_examples.png"
    classes = tuple(AAMI_HEARTBEAT_MAPPING)
    available = [index for index in range(len(classes)) if np.any(labels == index)]
    figure, axes = plt.subplots(
        len(available),
        1,
        figsize=(12, 2.5 * len(available)),
        squeeze=False,
    )
    for axis_row, class_index in enumerate(available):
        axis = axes[axis_row, 0]
        example_index = int(np.flatnonzero(labels == class_index)[0])
        time_axis = np.arange(segments.shape[1]) / sampling_frequency
        axis.plot(time_axis, segments[example_index], color="tab:blue")
        axis.axvline(0.2, color="tab:red", linestyle="--", label="Reference beat")
        axis.set_title(f"Example AAMI class {classes[class_index]}")
        axis.set_xlabel("Time around reference beat (seconds)")
        axis.set_ylabel("Amplitude")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _plot_class_distributions(
    distributions: dict[str, dict[str, int]],
    output_dir: Path,
) -> Path:
    """Save grouped AAMI class distributions for all splits."""
    path = output_dir / "class_distributions.png"
    class_names = tuple(AAMI_HEARTBEAT_MAPPING)
    split_names = tuple(distributions)
    x = np.arange(len(class_names))
    width = 0.8 / len(split_names)

    figure, axis = plt.subplots(figsize=(11, 6))
    for split_index, split_name in enumerate(split_names):
        counts = [distributions[split_name][name] for name in class_names]
        axis.bar(
            x + (split_index - (len(split_names) - 1) / 2) * width,
            counts,
            width,
            label=split_name,
        )
    axis.set_xticks(x, class_names)
    axis.set_xlabel("AAMI heartbeat class")
    axis.set_ylabel("Segment count")
    axis.set_title("Natural AAMI class distribution by dataset split")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _plot_annotated_segments(
    recording: dict[str, Any],
    filtered_signal: np.ndarray,
    output_dir: Path,
) -> Path:
    """Save a few reference-beat segments with their AAMI labels."""
    segments, labels, _, _ = extract_heartbeat_segments(recording, filtered_signal)
    path = output_dir / f"{recording['record_name']}_annotated_segments.png"
    example_count = min(6, len(segments))
    figure, axes = plt.subplots(example_count, 1, figsize=(12, 2.2 * example_count), squeeze=False)
    class_names = tuple(AAMI_HEARTBEAT_MAPPING)
    for index, axis in enumerate(axes[:, 0]):
        time_axis = np.arange(segments.shape[1]) / float(recording["sampling_frequency"])
        axis.plot(time_axis, segments[index], color="tab:blue")
        axis.axvline(0.2, color="tab:red", linestyle="--")
        axis.set_title(f"Reference annotation: AAMI class {class_names[labels[index]]}")
        axis.set_xlabel("Time around reference beat (seconds)")
        axis.set_ylabel("Amplitude")
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def run_preprocessing_pipeline(
    processed_dir: Path = PROCESSED_DATA_DIR,
    plot_dir: Path = PLOT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run segmentation, save arrays/metadata, and generate exploration plots."""
    processed_dir = Path(processed_dir)
    plot_dir = Path(plot_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    training_records, validation_records, testing_records = _split_recording_names()
    split_records = {
        "training": training_records,
        "validation": validation_records,
        "testing": testing_records,
    }
    loaded_splits: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    skipped_by_split: dict[str, dict[str, int]] = {}
    excluded_by_split: dict[str, dict[str, int]] = {}
    channel_choices: dict[str, dict[str, int]] = {}
    raw_annotation_counts: dict[str, dict[str, int]] = {}

    for split_name, record_names in split_records.items():
        loaded, skipped, excluded, channels, raw_symbols = _load_split(record_names)
        loaded_splits[split_name] = loaded
        skipped_by_split[split_name] = dict(skipped)
        excluded_by_split[split_name] = dict(excluded)
        channel_choices[split_name] = dict(channels)
        raw_annotation_counts[split_name] = dict(sorted(raw_symbols.items()))

    arrays: dict[str, np.ndarray] = {}
    distributions: dict[str, dict[str, int]] = {}
    recording_counts: dict[str, int] = {}
    for split_name, loaded in loaded_splits.items():
        segments, labels, used_records = _combine_split(loaded)
        arrays[f"X_{split_name}"] = segments
        arrays[f"y_{split_name}"] = labels
        distributions[split_name] = _class_distribution(labels)
        recording_counts[split_name] = len(used_records)

    expected_window = arrays["X_training"].shape[1]
    for split_name in split_records:
        segments = arrays[f"X_{split_name}"]
        labels = arrays[f"y_{split_name}"]
        if segments.ndim != 2 or segments.shape[1] != expected_window:
            raise ValueError(f"Invalid {split_name} ECG array shape: {segments.shape}")
        if labels.ndim != 1 or len(labels) != len(segments):
            raise ValueError(f"Invalid {split_name} label shape: {labels.shape}")
        if labels.size and (labels.min() < 0 or labels.max() >= len(AAMI_HEARTBEAT_MAPPING)):
            raise ValueError(f"Invalid {split_name} labels")

    overlap = (
        set(split_records["training"])
        & set(split_records["validation"])
        | set(split_records["training"]) & set(split_records["testing"])
        | set(split_records["validation"]) & set(split_records["testing"])
    )
    if overlap:
        raise ValueError(f"Recording overlap detected: {overlap}")

    np.savez_compressed(
        processed_dir / "mitdb_aami.npz",
        **arrays,
    )

    metadata = {
        "dataset": "MIT-BIH Arrhythmia Database 1.0.0",
        "class_mapping": AAMI_HEARTBEAT_MAPPING,
        "class_index": {name: index for index, name in enumerate(AAMI_HEARTBEAT_MAPPING)},
        "splits": split_records,
        "recording_counts": recording_counts,
        "recording_overlap": sorted(overlap),
        "class_distributions": distributions,
        "raw_annotation_counts_by_symbol": raw_annotation_counts,
        "raw_mapped_annotation_counts_by_class": {
            split_name: {
                aami_class: sum(
                    raw_annotation_counts[split_name].get(symbol, 0)
                    for symbol in symbols
                )
                for aami_class, symbols in AAMI_HEARTBEAT_MAPPING.items()
            }
            for split_name in split_records
        },
        "skipped_segments": skipped_by_split,
        "excluded_annotation_symbols": excluded_by_split,
        "channel_choices": channel_choices,
        "preprocessing": {
            "primary_channel": ECG_PRIMARY_CHANNEL,
            "fallback_channel": ECG_FALLBACK_CHANNEL,
            "filter_low_hz": ECG_FILTER_LOW_HZ,
            "filter_high_hz": ECG_FILTER_HIGH_HZ,
            "filter_order": ECG_FILTER_ORDER,
            "zero_phase": True,
            "heartbeat_before_seconds": HEARTBEAT_BEFORE_SECONDS,
            "heartbeat_after_seconds": HEARTBEAT_AFTER_SECONDS,
            "input_shape": list(arrays["X_training"].shape[1:]),
        },
        "excluded_records": sorted(
            set(recording.stem for recording in DATASET_LOCATION.glob("*.hea"))
            - set(DS1_RECORDS)
            - set(DS2_RECORDS)
        ),
    }
    import json

    (processed_dir / "mitdb_aami_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    representative = load_recording(DATASET_LOCATION / "100")
    if representative is None:
        raise RuntimeError("Representative recording 100 could not be loaded")
    channel_index, _ = select_ecg_channel(representative)
    filtered_representative = filter_ecg_signal(
        representative["signal"][:, channel_index],
        float(representative["sampling_frequency"]),
    )

    plot_paths = [
        _plot_original_vs_filtered(representative, plot_dir),
        _plot_segment_examples(
            arrays["X_training"],
            arrays["y_training"],
            plot_dir,
            float(representative["sampling_frequency"]),
        ),
        _plot_class_distributions(distributions, plot_dir),
        _plot_annotated_segments(representative, filtered_representative, plot_dir),
    ]
    metadata["plot_paths"] = [str(path) for path in plot_paths]
    (processed_dir / "mitdb_aami_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return metadata


def main() -> None:
    """Run the complete Milestone 3 preprocessing pipeline."""
    metadata = run_preprocessing_pipeline()
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
