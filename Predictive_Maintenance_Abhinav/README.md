# Predictive Maintenance — Abhinav's software starter

## 1. Install
Open a terminal in this folder and run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## 2. Test without ESP32
```bash
python src/data_logger.py --simulate --label normal
```
Stop with Ctrl+C. This creates a raw CSV in `data/raw/`.

## 3. Preprocess a raw run
Use the filename printed by the logger:
```bash
python src/preprocess.py data/raw/run_YYYYMMDD_HHMMSS_xxxxxx.csv
```
Cleaned samples and window features are saved in `data/processed/`.

## 4. Use real ESP32
Close Arduino Serial Monitor first. Find the ESP32 COM port in Windows Device Manager.
```bash
python src/data_logger.py --port COM3 --baud 115200 --label normal
```
The ESP32 must send exactly eight comma-separated numeric values per line:
`ms,current_mA,bus_V,temp_C,ax_g,ay_g,az_g,pwm_pct`

## 5. Live prediction
Ask Kalaimugilan to provide the trained `model.joblib` and matching `scaler.joblib`.
Put both files in `models/`. The model must be trained with the exact feature names/order
from `src/features.py`, or this live inference code must be updated to match the team's
final feature specification.

```bash
python src/live_monitor.py --port COM3 --baud 115200
```

## 6. Dashboard
In another terminal, from the project root:
```bash
streamlit run src/dashboard.py
```

## Important team hand-offs
- Confirm the sensor units, baud rate, sample rate and ESP32 CSV order with Electrical.
- Confirm the feature list and feature order with Sameer.
- Confirm the model and scaler input format with Kalaimugilan.
- The live monitor sends `ALERT,1` or `ALERT,0` to ESP32. Electrical must implement this command.
- The example simulated sensor values are fake and must not be reported as experimental results.
- The preprocessing spike and smoothing settings are starter settings; validate them against real sensor data.
