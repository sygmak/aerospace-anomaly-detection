from data.synthetic_data import generate_telemetry
from agents.anomaly_agent import AnomalyDetectionAgent
import numpy as np

MODEL_PATH = "models/autoencoder.h5"
SCALER_PATH = "models/scaler.pkl"
WINDOW_SIZE = 50

# Generate telemetry with multiple anomaly periods
df, anomaly_periods = generate_telemetry(
    anomaly_periods=[(1200, 1400), (1600, 1800)]
)

# Threshold should be computed on NORMAL DATA ONLY
# Example: use training statistics or precomputed value
THRESHOLD = 0.03  # adjust based on training run

agent = AnomalyDetectionAgent(
    model_path=MODEL_PATH,
    scaler_path=SCALER_PATH,
    window_size=WINDOW_SIZE,
    threshold=THRESHOLD,
    results_dir="results"
)

agent.run_online_detection(df)
agent.save_results()
