"""Project entry point for ECG arrhythmia detection."""

from pathlib import Path

from config import MODEL_OUTPUT_DIR


def main() -> None:
    """Display the completed workflow and reproducible entry commands."""
    print("ECG Arrhythmia Detection Using Deep Learning")
    print()
    print("Planned workflow:")
    print("1. Load and inspect MIT-BIH recordings.")
    print("2. Filter ECG signals and segment reference beats.")
    print("3. Train a 1D CNN using the patient-level DS1/DS2 split.")
    print("4. Evaluate the selected second-experiment model on the untouched test set.")
    print("5. Run inference using the same per-heartbeat normalization.")
    print()
    print("Available entry commands:")
    print("  python -m src.preprocessing")
    print("  python -m src.train")
    print('  python -c "from src.train import main_second_experiment; main_second_experiment()"')
    print("  python -m src.evaluate")
    print()
    selected_model = MODEL_OUTPUT_DIR / "ecg_1d_cnn_second_experiment.keras"
    print(f"Selected model: {Path(selected_model)}")


if __name__ == "__main__":
    main()
