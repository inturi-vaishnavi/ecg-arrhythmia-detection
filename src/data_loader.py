"""Discover and inspect local MIT-BIH ECG recordings."""

from collections import Counter
from pathlib import Path
from typing import Any

import wfdb

from config import DATASET_LOCATION


def _record_stem(record_path: Path) -> Path:
    """Return a path without any supported WFDB file suffix."""
    if record_path.suffix in {".hea", ".dat", ".atr"}:
        return record_path.with_suffix("")
    return record_path


def discover_recordings(dataset_location: Path = DATASET_LOCATION) -> list[Path]:
    """Return available local recording stems that have headers."""
    dataset_location = Path(dataset_location)
    if not dataset_location.is_dir():
        return []
    return sorted(
        path.with_suffix("")
        for path in dataset_location.glob("*.hea")
        if path.is_file()
    )


def load_recording(record_path: Path) -> dict[str, Any] | None:
    """Load a local recording and its reference annotations.

    Returns a dictionary containing WFDB metadata, or None when the recording
    is missing or unreadable.
    """
    record_path = _record_stem(Path(record_path))
    header_path = record_path.with_suffix(".hea")
    annotation_path = record_path.with_suffix(".atr")

    if not header_path.is_file():
        return None
    if not annotation_path.is_file():
        return None

    try:
        record = wfdb.rdrecord(str(record_path))
        annotation = wfdb.rdann(str(record_path), "atr")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Could not load {record_path.name}: {exc}")
        return None

    return {
        "record_name": record.record_name,
        "record_path": record_path,
        "signal": record.p_signal,
        "sampling_frequency": record.fs,
        "signal_dimensions": record.p_signal.shape,
        "channel_names": list(record.sig_name),
        "units": list(record.units),
        "comments": list(record.comments),
        "signal_length": record.sig_len,
        "annotation": annotation,
        "annotation_symbols": Counter(annotation.symbol),
        "annotation_count": len(annotation.symbol),
    }


def annotation_distribution(recording: dict[str, Any]) -> dict[str, int]:
    """Return annotation symbol counts for a loaded recording."""
    return dict(recording["annotation_symbols"])


def inspect_dataset(
    dataset_location: Path = DATASET_LOCATION,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Load all discoverable recordings and report failures."""
    recordings: list[dict[str, Any]] = []
    problems: list[str] = []

    for record_path in discover_recordings(dataset_location):
        recording = load_recording(record_path)
        if recording is None:
            problems.append(record_path.name)
            continue
        recordings.append(recording)

    return recordings, problems


def print_recording_summary(recording: dict[str, Any]) -> None:
    """Print key metadata and annotation counts for a loaded recording."""
    print(f"Recording: {recording['record_name']}")
    print(f"Sampling frequency: {recording['sampling_frequency']} Hz")
    print(f"Signal dimensions: {recording['signal_dimensions']}")
    print(f"Channel names: {recording['channel_names']}")
    print(f"Units: {recording['units']}")
    print(f"Metadata comments: {recording['comments']}")
    print(f"Annotations: {recording['annotation_count']}")
    print(f"Annotation distribution: {annotation_distribution(recording)}")
