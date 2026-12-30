"""Generate initial MIT-BIH ECG signal and annotation plots."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from config import PLOT_OUTPUT_DIR
from src.data_loader import load_recording


def generate_exploration_plots(
    record_path: Path,
    output_dir: Path = PLOT_OUTPUT_DIR,
    segment_seconds: float = 10.0,
) -> list[Path]:
    """Save signal/annotation and annotation-distribution plots."""
    recording = load_recording(record_path)
    if recording is None:
        raise FileNotFoundError(f"Could not load recording: {record_path}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    signal = recording["signal"]
    sampling_frequency = float(recording["sampling_frequency"])
    annotation = recording["annotation"]
    channel_names = recording["channel_names"]
    signal_duration = signal.shape[0] / sampling_frequency
    segment_seconds = min(segment_seconds, signal_duration)
    segment_samples = int(segment_seconds * sampling_frequency)
    time_seconds = np.arange(segment_samples) / sampling_frequency

    segment_annotations = [
        (sample / sampling_frequency, symbol)
        for sample, symbol in zip(annotation.sample, annotation.symbol)
        if sample < segment_samples
    ]

    signal_path = output_dir / f"{recording['record_name']}_signal_annotations.png"
    figure, axes = plt.subplots(
        signal.shape[1],
        1,
        figsize=(12, 3.5 * signal.shape[1]),
        sharex=True,
        squeeze=False,
    )
    for channel_index, axis in enumerate(axes[:, 0]):
        axis.plot(
            time_seconds,
            signal[:segment_samples, channel_index],
            color="tab:blue",
            linewidth=0.8,
            label=channel_names[channel_index],
        )
        if segment_annotations:
            annotation_times = [item[0] for item in segment_annotations]
            annotation_values = [
                signal[min(int(t * sampling_frequency), segment_samples - 1), channel_index]
                for t in annotation_times
            ]
            axis.scatter(
                annotation_times,
                annotation_values,
                color="tab:red",
                s=18,
                zorder=3,
                label="Reference beat",
            )
            for annotation_time, symbol in segment_annotations:
                axis.annotate(
                    symbol,
                    (annotation_time, signal[min(int(annotation_time * sampling_frequency), segment_samples - 1), channel_index]),
                    xytext=(0, 8),
                    textcoords="offset points",
                    fontsize=7,
                )
        axis.set_ylabel(f"Amplitude ({recording['units'][channel_index]})")
        axis.set_title(
            f"MIT-BIH {recording['record_name']} - Channel {channel_names[channel_index]}"
        )
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
    axes[-1, 0].set_xlabel("Time (seconds)")
    figure.suptitle(
        f"ECG signal segment with reference annotations ({segment_seconds:g} seconds)"
    )
    figure.tight_layout()
    figure.savefig(signal_path, dpi=150)
    plt.close(figure)

    distribution = Counter(annotation.symbol)
    symbols = sorted(distribution)
    counts = [distribution[symbol] for symbol in symbols]
    distribution_path = output_dir / f"{recording['record_name']}_annotation_distribution.png"
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.bar(symbols, counts, color="tab:purple")
    axis.set_xlabel("Annotation symbol")
    axis.set_ylabel("Count")
    axis.set_title(f"MIT-BIH {recording['record_name']} reference annotation distribution")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(distribution_path, dpi=150)
    plt.close(figure)

    return [signal_path, distribution_path]


def main() -> None:
    """Parse arguments and generate the plots."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "record",
        nargs="?",
        type=Path,
        default=Path("data/raw/100"),
        help="Local WFDB recording stem (default: data/raw/100)",
    )
    parser.add_argument(
        "--segment-seconds",
        type=float,
        default=10.0,
        help="Signal segment duration in seconds (default: 10)",
    )
    arguments = parser.parse_args()
    plots = generate_exploration_plots(
        arguments.record,
        segment_seconds=arguments.segment_seconds,
    )
    for plot in plots:
        print(plot)


if __name__ == "__main__":
    main()
