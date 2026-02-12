import numpy as np
import pandas as pd
from pathlib import Path
from tensorflow.keras.models import load_model
import joblib


class AnomalyDetectionAgent:
    """
    Online anomaly detection agent using LSTM autoencoder
    """

    def __init__(
        self,
        model_path: str,
        scaler_path: str,
        window_size: int,
        threshold: float,
        results_dir: str = "results"
    ):
        self.model = load_model(model_path, compile=False)
        self.scaler = joblib.load(scaler_path)
        
        print("Model and scaler loaded successfully")

        self.window_size = window_size
        self.threshold = threshold

        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)

        self.anomaly_scores = []
        self.anomaly_flags = []

        print("✅ AnomalyDetectionAgent initialized")

    def preprocess(self, df: pd.DataFrame) -> np.ndarray:
        X = df.drop(columns=["time"]).values
        return self.scaler.transform(X)

    def run_online_detection(self, df: pd.DataFrame):
        """
        Online telemetry monitoring
        """
        X_scaled = self.preprocess(df)

        print("▶ Starting online anomaly detection...", flush=True)

        for t in range(self.window_size, len(X_scaled)):
            window = X_scaled[t - self.window_size:t]
            window = np.expand_dims(window, axis=0).astype(np.float32)

            recon = self.model.predict(window, verbose=0)
            error = np.mean((window - recon) ** 2)

            self.anomaly_scores.append(error)
            is_anomaly = int(error > self.threshold)
            self.anomaly_flags.append(is_anomaly)

            if is_anomaly:
                print(
                    f"⚠️ Anomaly detected at t={t} | score={error:.4f}",
                    flush=True
                )

        print("✔ Online detection finished")

    def save_results(self):
        df_out = pd.DataFrame({
            "time": range(self.window_size, self.window_size + len(self.anomaly_scores)),
            "anomaly_score": self.anomaly_scores,
            "is_anomaly": self.anomaly_flags
        })

        csv_path = self.results_dir / "anomaly_scores.csv"
        df_out.to_csv(csv_path, index=False)

        with open(self.results_dir / "summary.txt", "w") as f:
            f.write("AI-Based Aerospace Anomaly Detection Report\n")
            f.write("=========================================\n\n")
            f.write(f"Total windows analysed: {len(self.anomaly_scores)}\n")
            f.write(f"Anomalies detected: {sum(self.anomaly_flags)}\n")
            f.write(f"Threshold: {self.threshold:.6f}\n")

        print(f"📁 Results saved to /{self.results_dir} directory as summary.txt")
