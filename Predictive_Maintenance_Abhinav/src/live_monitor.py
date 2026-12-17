"""
B10/B11: Live ESP32 reader, feature extraction, model inference and alert output.
Expected files from Kalaimugilan:
    models/model.joblib
    models/scaler.joblib

Run:
    python src/live_monitor.py --port COM3 --baud 115200

The ESP32 firmware must be programmed to understand the outgoing command
ALERT,1 or ALERT,0. Agree this command format with the electrical teammate.
"""
import argparse
import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import pandas as pd
import joblib

from features import SENSOR_COLUMNS, features_frame

STREAM_COLUMNS = [
    "esp32_ms", "current_mA", "bus_V", "temp_C",
    "ax_g", "ay_g", "az_g", "pwm_pct"
]


def parse_sensor_line(line):
    parts = line.strip().split(",")
    if len(parts) != len(STREAM_COLUMNS):
        return None
    try:
        values = [float(x) for x in parts]
    except ValueError:
        return None
    return dict(zip(STREAM_COLUMNS, values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--window-samples", type=int, default=20,
                        help="Number of readings per prediction window")
    parser.add_argument("--model", default="models/model.joblib")
    parser.add_argument("--scaler", default="models/scaler.joblib")
    parser.add_argument("--no-alert-output", action="store_true")
    args = parser.parse_args()

    import serial
    model_path, scaler_path = Path(args.model), Path(args.scaler)
    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(
            "Model/scaler not found. Ask Kalaimugilan for model.joblib and scaler.joblib "
            "and place them in the models folder."
        )

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    ser = serial.Serial(args.port, args.baud, timeout=2)
    time.sleep(2)

    Path("data").mkdir(exist_ok=True)
    output = Path("data/live_data.csv")
    if not output.exists():
        with output.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=[
                "pc_timestamp", *STREAM_COLUMNS, "prediction", "confidence", "alert"
            ]).writeheader()

    buffer = deque(maxlen=args.window_samples)
    print("Live monitoring started. Press Ctrl+C to stop.")

    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore")
            row = parse_sensor_line(line)
            if row is None:
                continue

            buffer.append(row)
            if len(buffer) < args.window_samples:
                continue

            window = pd.DataFrame(list(buffer))
            X = features_frame(window)
            X_scaled = scaler.transform(X)

            prediction = str(model.predict(X_scaled)[0])
            confidence = ""
            if hasattr(model, "predict_proba"):
                try:
                    confidence = float(max(model.predict_proba(X_scaled)[0]))
                except Exception:
                    confidence = ""

            # All non-normal labels are treated as alerts.
            alert = prediction.lower() != "normal"
            if not args.no_alert_output:
                ser.write(b"ALERT,1\n" if alert else b"ALERT,0\n")

            record = {
                "pc_timestamp": datetime.now().isoformat(timespec="seconds"),
                **row,
                "prediction": prediction,
                "confidence": confidence,
                "alert": alert,
            }
            with output.open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=list(record.keys())).writerow(record)

            print(f"Motor status: {prediction} | Alert: {alert} | Confidence: {confidence}")
            buffer.clear()

    except KeyboardInterrupt:
        print("\nLive monitoring stopped.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
