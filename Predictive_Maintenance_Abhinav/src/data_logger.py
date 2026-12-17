"""
B2/B3: Read ESP32 CSV data and save labelled raw data.
Expected ESP32 line:
ms,current_mA,bus_V,temp_C,ax_g,ay_g,az_g,pwm_pct

Run with hardware:
    python src/data_logger.py --port COM3 --baud 115200 --label normal

Run without hardware:
    python src/data_logger.py --simulate --label normal
"""
import argparse
import csv
import random
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

COLUMNS = [
    "esp32_ms", "current_mA", "bus_V", "temp_C",
    "ax_g", "ay_g", "az_g", "pwm_pct"
]
LABELS = {"normal", "overload", "imbalance", "loose", "overheat", "low_voltage"}
OUTPUT_DIR = Path("data/raw")


def label_input(current_label):
    """A separate input thread lets the operator change the label during a run."""
    state = {"label": current_label, "stop": False}

    def worker():
        while not state["stop"]:
            try:
                new_label = input(
                    "\nType a new label (normal/overload/imbalance/loose/"
                    "overheat/low_voltage), or press Enter to keep current: "
                ).strip().lower()
                if new_label in LABELS:
                    state["label"] = new_label
                    print(f"Label changed to: {new_label}")
                elif new_label:
                    print("Unknown label. Existing label retained.")
            except EOFError:
                break

    threading.Thread(target=worker, daemon=True).start()
    return state


def parse_line(line):
    parts = line.strip().split(",")
    if len(parts) != len(COLUMNS):
        return None
    try:
        values = [float(x) for x in parts]
    except ValueError:
        return None
    return dict(zip(COLUMNS, values))


def simulated_row(i, label):
    """Fake sensor values for testing the software before hardware is ready."""
    current = 250 + random.uniform(-8, 8)
    voltage = 12 + random.uniform(-0.2, 0.2)
    temp = 35 + random.uniform(-1, 1)
    vibration = 0.25 + random.uniform(-0.05, 0.05)

    if label == "overload":
        current += 100
    elif label == "overheat":
        temp += 25
    elif label in ("imbalance", "loose"):
        vibration += 0.8
    elif label == "low_voltage":
        voltage -= 3

    return {
        "esp32_ms": i * 100,
        "current_mA": current,
        "bus_V": voltage,
        "temp_C": temp,
        "ax_g": vibration,
        "ay_g": vibration * 0.7,
        "az_g": vibration * 0.5,
        "pwm_pct": 60,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM3", help="Example: COM3 on Windows or /dev/ttyUSB0 on Linux")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--label", default="normal", choices=sorted(LABELS))
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    output_file = OUTPUT_DIR / f"run_{run_id}.csv"
    state = label_input(args.label)

    serial_conn = None
    if not args.simulate:
        import serial
        serial_conn = serial.Serial(args.port, args.baud, timeout=2)
        time.sleep(2)  # Many ESP32 boards reset when serial opens.

    print(f"Saving raw data to: {output_file}")
    print("Press Ctrl+C to stop. Raw data is kept unchanged.")

    count = dropped = 0
    start = time.time()
    try:
        with output_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["pc_timestamp", "run_id", "label"] + COLUMNS
            )
            writer.writeheader()

            while True:
                if args.simulate:
                    row = simulated_row(count, state["label"])
                    time.sleep(0.1)
                else:
                    line = serial_conn.readline().decode("utf-8", errors="ignore")
                    row = parse_line(line)
                    if row is None:
                        if line.strip():
                            dropped += 1
                        continue

                record = {
                    "pc_timestamp": datetime.now().isoformat(timespec="milliseconds"),
                    "run_id": run_id,
                    "label": state["label"],
                    **row,
                }
                writer.writerow(record)
                f.flush()
                count += 1

                if count % 10 == 0:
                    print(f"Samples: {count} | Dropped: {dropped} | Label: {state['label']}")

    except KeyboardInterrupt:
        print("\nLogger stopped.")
    finally:
        state["stop"] = True
        if serial_conn:
            serial_conn.close()
        elapsed = time.time() - start
        print(f"Run ID: {run_id}")
        print(f"Samples saved: {count}; dropped lines: {dropped}; duration: {elapsed:.1f}s")
        print(f"Raw file: {output_file}")


if __name__ == "__main__":
    main()
