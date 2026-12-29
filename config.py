"""Central project configuration.

Sampling rates are recording-specific metadata and must be read from each
MIT-BIH recording when it is loaded rather than fixed in this module.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_LOCATION = PROJECT_ROOT / "data" / "raw"

# Set from each recording's wfdb metadata during loading.
SAMPLING_FREQUENCY = None

ECG_INPUT_DURATION_SECONDS = 1.0
ECG_INPUT_CHANNELS = 1

RANDOM_SEED = 42

MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"
PLOT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "plots"
REPORT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"
