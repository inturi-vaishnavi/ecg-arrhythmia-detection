"""Run inference with trained ECG classification models."""

from pathlib import Path

import numpy as np
from tensorflow import keras

from config import AAMI_HEARTBEAT_MAPPING
from src.preprocessing import normalize_heartbeat_segments


def predict_heartbeat_segments(
    segments: np.ndarray,
    model_path: Path,
) -> np.ndarray:
    """Predict AAMI classes using the exact training heartbeat normalization."""
    normalized_segments = normalize_heartbeat_segments(np.asarray(segments))
    model = keras.models.load_model(model_path)
    probabilities = model.predict(normalized_segments[..., np.newaxis], verbose=0)
    return np.argmax(probabilities, axis=1)


def predict_heartbeat_classes(
    segments: np.ndarray,
    model_path: Path,
) -> list[str]:
    """Return AAMI class names for heartbeat segments."""
    class_names = tuple(AAMI_HEARTBEAT_MAPPING)
    predicted_indices = predict_heartbeat_segments(segments, model_path)
    return [class_names[int(index)] for index in predicted_indices]
