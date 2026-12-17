"""
B10: Streamlit dashboard for the live_monitor.py output.
Run from project root:
    streamlit run src/dashboard.py
"""
from pathlib import Path
import time
import pandas as pd
import streamlit as st

DATA_FILE = Path("data/live_data.csv")

st.set_page_config(page_title="Motor Predictive Maintenance", layout="wide")
st.title("AI-Based Predictive Maintenance")
st.caption("Industrial conveyor motor — live monitoring dashboard")

refresh = st.sidebar.checkbox("Auto refresh every 3 seconds", value=True)

if not DATA_FILE.exists():
    st.info("No live data yet. Start src/live_monitor.py first, or create data/live_data.csv.")
    st.stop()

try:
    df = pd.read_csv(DATA_FILE)
except (pd.errors.EmptyDataError, PermissionError):
    st.warning("Live data file is currently being written. Refresh shortly.")
    st.stop()

if df.empty:
    st.info("Waiting for sensor readings...")
    st.stop()

latest = df.iloc[-1]
status = str(latest.get("prediction", "Waiting"))
alert = str(latest.get("alert", "False")).lower() in ("true", "1")

a, b, c, d = st.columns(4)
a.metric("Current (mA)", f"{latest.get('current_mA', 0):.2f}")
b.metric("Voltage (V)", f"{latest.get('bus_V', 0):.2f}")
c.metric("Temperature (°C)", f"{latest.get('temp_C', 0):.2f}")
d.metric("Motor status", status)

if alert:
    st.error(f"WARNING: Motor condition predicted as {status}")
else:
    st.success("Motor status: NORMAL")

if "confidence" in df.columns and pd.notna(latest.get("confidence")):
    st.metric("Model confidence", f"{float(latest['confidence'])*100:.1f}%")

st.subheader("Sensor readings")
for column, label in [
    ("current_mA", "Current (mA)"),
    ("temp_C", "Temperature (°C)"),
    ("bus_V", "Voltage (V)"),
]:
    if column in df.columns:
        st.line_chart(df.tail(200).set_index("pc_timestamp")[[column]], height=180)

st.subheader("Recent alert history")
if "alert" in df.columns:
    history = df[df["alert"].astype(str).str.lower().isin(["true", "1"])].tail(20)
    if history.empty:
        st.write("No alerts recorded.")
    else:
        st.dataframe(history[["pc_timestamp", "prediction", "alert"]], use_container_width=True)

st.caption(f"Last reading: {latest.get('pc_timestamp', 'unknown')}")

if refresh:
    time.sleep(3)
    st.rerun()
