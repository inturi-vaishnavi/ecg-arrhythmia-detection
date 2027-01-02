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
ECG_PRIMARY_CHANNEL = "MLII"
ECG_FALLBACK_CHANNEL = "V5"

# Bandpass settings for ECG preprocessing (Hz). Filtering is zero-phase.
ECG_FILTER_LOW_HZ = 0.5
ECG_FILTER_HIGH_HZ = 40.0
ECG_FILTER_ORDER = 4

# Reference-annotation heartbeat windows, measured around each beat.
HEARTBEAT_BEFORE_SECONDS = 0.2
HEARTBEAT_AFTER_SECONDS = 0.4

# MIT-BIH inter-patient split established for this experiment.
DS1_RECORDS = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230",
)
DS2_RECORDS = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
    "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
    "233", "234",
)

# Deterministic recording-level validation holdout from DS1.
VALIDATION_RECORDS = ("215", "220", "223", "230")

# MIT-BIH annotation symbols mapped to AAMI heartbeat categories.
AAMI_HEARTBEAT_MAPPING = {
    "N": ("N", "L", "R", "e", "j"),
    "S": ("A", "a", "J", "S"),
    "V": ("V", "E"),
    "F": ("F",),
    "Q": ("/", "f", "Q"),
}

RANDOM_SEED = 42

# Milestone 4 training configuration.
TRAINING_BATCH_SIZE = 128
TRAINING_MAX_EPOCHS = 50
TRAINING_EARLY_STOPPING_PATIENCE = 8
TRAINING_REDUCE_LR_PATIENCE = 3
TRAINING_REDUCE_LR_FACTOR = 0.5
TRAINING_MIN_LEARNING_RATE = 1e-6
TRAINING_LEARNING_RATE = 1e-3
TRAINING_MODEL_NAME = "ecg_1d_cnn.keras"

MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"
PLOT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "plots"
REPORT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
