
import os
from data.synthetic_data import generate_telemetry
import matplotlib.pyplot as plt

from src.preprocessing import scale_data, create_windows
from src.model import build_lstm_autoencoder
from src.anomaly_detection import reconstruction_error, compute_threshold

# -------------------------------
# Configuration
# -------------------------------
WINDOW_SIZE = 50
ANOMALY_START = 1200
FEATURES = ["temperature", "pressure", "vibration", "power"]

# -------------------------------
# Data Generation
# -------------------------------
#df = generate_telemetry()
df, anomaly_periods = generate_telemetry()
X = df[FEATURES].values

# -------------------------------
# Preprocessing
# -------------------------------
X_scaled, scaler = scale_data(X)
X_windows = create_windows(X_scaled, WINDOW_SIZE)

train_windows = X_windows[:ANOMALY_START - WINDOW_SIZE]
test_windows = X_windows

# -------------------------------
# Model
# -------------------------------
model = build_lstm_autoencoder(
    timesteps=WINDOW_SIZE,
    n_features=len(FEATURES)
)

model.fit(
    train_windows,
    train_windows,
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    shuffle=True
)

# store trainmned model 
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
from tensorflow.keras.optimizers import Adam
model.compile(optimizer=Adam(0.001), loss="mean_squared_error")
model.save(f"{MODEL_DIR}/autoencoder.h5", save_format="h5")
import joblib

joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")

# -------------------------------
# Anomaly Detection
# -------------------------------
reconstructed = model.predict(test_windows)
errors = reconstruction_error(test_windows, reconstructed)
threshold = compute_threshold(errors[:ANOMALY_START])

# -------------------------------
# Visualization
# -------------------------------
plt.figure(figsize=(12, 4))
plt.plot(errors, label="Anomaly Score")
plt.axhline(threshold, color="red", linestyle="--", label="Threshold")
plt.axvline(ANOMALY_START, color="black", linestyle=":", label="Anomaly Start")
plt.legend()
plt.title("Model Training for Telemetry Anomaly Detection")
plt.xlabel("Time Window")
plt.ylabel("Reconstruction Error")
plt.tight_layout()
plt.show()
from sklearn.preprocessing import StandardScaler