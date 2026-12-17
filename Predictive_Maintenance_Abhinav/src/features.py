"""
Shared feature extraction contract.
The SAME feature names and order must be used when Kalaimugilan trains the model
and when the live system makes predictions.

This is a starter feature set. Confirm/freeze it with Sameer and Kalaimugilan
before model training.
"""
import numpy as np
import pandas as pd

SENSOR_COLUMNS = [
    "current_mA", "bus_V", "temp_C", "ax_g", "ay_g", "az_g", "pwm_pct"
]


def feature_names():
    names = []
    for col in SENSOR_COLUMNS:
        names.extend([f"{col}_mean", f"{col}_std", f"{col}_rms",
                      f"{col}_min", f"{col}_max", f"{col}_ptp"])
    return names


def extract_features(window: pd.DataFrame) -> dict:
    result = {}
    for col in SENSOR_COLUMNS:
        values = pd.to_numeric(window[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(values) == 0:
            values = np.array([0.0])
        result[f"{col}_mean"] = float(np.mean(values))
        result[f"{col}_std"] = float(np.std(values))
        result[f"{col}_rms"] = float(np.sqrt(np.mean(values ** 2)))
        result[f"{col}_min"] = float(np.min(values))
        result[f"{col}_max"] = float(np.max(values))
        result[f"{col}_ptp"] = float(np.ptp(values))
    return result


def features_frame(window: pd.DataFrame) -> pd.DataFrame:
    """Return one-row feature DataFrame in the agreed, stable column order."""
    values = extract_features(window)
    return pd.DataFrame([[values[name] for name in feature_names()]],
                        columns=feature_names())
