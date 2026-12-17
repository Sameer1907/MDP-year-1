"""
B4: Clean raw logger CSVs and split them into fixed-duration windows.
Usage:
    python src/preprocess.py data/raw/run_xxx.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from features import SENSOR_COLUMNS, extract_features

REQUIRED = ["pc_timestamp", "run_id", "label", "esp32_ms"] + SENSOR_COLUMNS


def clean_data(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = df.copy()
    for col in SENSOR_COLUMNS + ["esp32_ms"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=SENSOR_COLUMNS + ["label", "run_id"])
    data = data.drop_duplicates()
    data = data.sort_values(["run_id", "esp32_ms"])

    # Replace impossible sensor spikes using a rolling median rule.
    # Review limits with the hardware team before using on final experimental data.
    for col in SENSOR_COLUMNS:
        rolling_median = data.groupby("run_id")[col].transform(
            lambda s: s.rolling(11, center=True, min_periods=1).median()
        )
        deviation = (data[col] - rolling_median).abs()
        mad = deviation.groupby(data["run_id"]).transform("median")
        outlier = deviation > (8 * mad.replace(0, np.nan))
        data.loc[outlier.fillna(False), col] = rolling_median[outlier.fillna(False)]

        # Light smoothing; preserve the original raw file separately.
        data[col] = data.groupby("run_id")[col].transform(
            lambda s: s.rolling(3, min_periods=1).mean()
        )

    return data


def make_windows(df, window_seconds=2.0):
    rows = []
    for (run_id, label), group in df.groupby(["run_id", "label"], sort=False):
        group = group.sort_values("esp32_ms").copy()
        start_ms = group["esp32_ms"].iloc[0]
        group["window_id"] = ((group["esp32_ms"] - start_ms) /
                              (window_seconds * 1000)).astype(int)

        for window_id, window in group.groupby("window_id"):
            if len(window) < 3:
                continue
            features = extract_features(window)
            rows.append({
                "run_id": run_id,
                "label": label,
                "window_id": int(window_id),
                "samples_in_window": len(window),
                **features,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("--window-seconds", type=float, default=2.0)
    args = parser.parse_args()

    source = Path(args.input_csv)
    df = pd.read_csv(source)
    cleaned = clean_data(df)
    windows = make_windows(cleaned, args.window_seconds)

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = out_dir / f"{source.stem}_cleaned.csv"
    windows_path = out_dir / f"{source.stem}_windows.csv"
    cleaned.to_csv(cleaned_path, index=False)
    windows.to_csv(windows_path, index=False)

    print(f"Cleaned samples: {len(cleaned)} -> {cleaned_path}")
    print(f"Created windows: {len(windows)} -> {windows_path}")
    print("Raw input file was not modified.")


if __name__ == "__main__":
    main()
