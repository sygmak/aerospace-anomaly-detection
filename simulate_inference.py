import os
import numpy as np
import matplotlib.pyplot as plt
import joblib

from tensorflow.keras.models import load_model
from data.synthetic_data import generate_telemetry
from src.preprocessing import create_windows

# -------------------------------
# Configuration
# -------------------------------
WINDOW_SIZE = 50
FEATURES = ["temperature", "pressure", "vibration", "power"]
MODEL_PATH = "models/autoencoder.h5"
SCALER_PATH = "models/scaler.pkl"
ANOMALY_START = 1200

# -------------------------------
# Load model & scaler
# -------------------------------
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("Model and scaler loaded successfully")

# -------------------------------
# Simulate new telemetry stream
# -------------------------------
from data.synthetic_data import generate_telemetry

df, anomaly_periods = generate_telemetry()
# df = generate_telemetry(
#     n_steps=2000,
#     anomaly_start=ANOMALY_START
# )

X = df[FEATURES].values
X_scaled = scaler.transform(X)

# -------------------------------
# Create sliding windows
# -------------------------------
X_windows = create_windows(X_scaled, WINDOW_SIZE)

# -------------------------------
# Run inference
# -------------------------------
reconstructed = model.predict(X_windows)
errors = np.mean(
    np.square(X_windows - reconstructed),
    axis=(1, 2)
)

# Threshold based on early (normal) period
threshold = errors[:ANOMALY_START].mean() + 3 * errors[:ANOMALY_START].std()
anomalies = errors > threshold

# -------------------------------
# Align time axis
# -------------------------------
time_axis = df["time"].values[WINDOW_SIZE:]

# -------------------------------
# Visualization
# -------------------------------
fig, axs = plt.subplots(5, 1, figsize=(14, 10), sharex=True)

axs[0].plot(df["time"], df["temperature"])
axs[0].set_ylabel("Temperature")

axs[1].plot(df["time"], df["pressure"])
axs[1].set_ylabel("Pressure")

axs[2].plot(df["time"], df["vibration"])
axs[2].set_ylabel("Vibration")

axs[3].plot(df["time"], df["power"])
axs[3].set_ylabel("Power")

axs[4].plot(time_axis, errors, label="Anomaly Score")
axs[4].axhline(threshold, color="red", linestyle="--", label="Threshold")
axs[4].set_ylabel("Anomaly Score")
axs[4].legend()

for ax in axs:
    ax.axvline(ANOMALY_START, color="black", linestyle=":", alpha=0.7)

axs[-1].set_xlabel("Time")

import numpy as np

print("Starting online anomaly simulation...", flush=True)

anomaly_scores = []
anomaly_flags = []

for t in range(WINDOW_SIZE, len(X_scaled)):
    window = X_scaled[t - WINDOW_SIZE:t][None, :, :].astype(np.float32)
    recon = model.predict(window, verbose=0)

    error = np.mean((window - recon) ** 2)
    anomaly_scores.append(error)
    anomaly_flags.append(int(error > threshold))

    if error > threshold:
        print(f"⚠️ Anomaly detected at t={t} | score={error:.4f}", flush=True)

import pandas as pd
from pathlib import Path

results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

df_scores = pd.DataFrame({
    "time": range(WINDOW_SIZE, len(X_scaled)),
    "anomaly_score": anomaly_scores,
    "is_anomaly": anomaly_flags
})

df_scores.to_csv(results_dir / "anomaly_scores.csv", index=False)


plt.suptitle("Simulation Using Trained LSTM Autoencoder")
plt.tight_layout()
plt.show()


