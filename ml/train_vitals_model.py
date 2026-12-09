"""Train the WellSpan vital-sign anomaly detector on synthetic normal-range samples.

This is a demonstration model, not a clinical model. It is not trained on real patient data.
"""
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE / "ml" / "saved_model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "vital_anomaly_detector.joblib"
SCALER_PATH = MODEL_DIR / "vital_scaler.joblib"
REPORT_PATH = MODEL_DIR / "vital_training_report.json"
FEATURES = ["heartRate_BPM", "spo2_percent", "temperature_C"]

def main():
    rng = np.random.default_rng(42)
    n = 8000
    x = np.column_stack([
        np.clip(rng.normal(78, 9, n), 52, 110),
        np.clip(rng.normal(97.8, 0.8, n), 95, 100),
        np.clip(rng.normal(36.8, 0.25, n), 36.0, 37.5),
    ])
    scaler = StandardScaler().fit(x)
    model = IsolationForest(n_estimators=250, contamination=.04, random_state=42, n_jobs=-1).fit(scaler.transform(x))
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    report = {
      "model": "IsolationForest", "task": "multivariate vital-sign anomaly detection",
      "features": FEATURES, "training_samples": n, "training_data": "synthetic normal-range demonstration data",
      "contamination_parameter": 0.04,
      "normal_generation_ranges": {"heartRate_BPM": "normal mean 78, SD 9, clipped 52-110", "spo2_percent": "normal mean 97.8, SD 0.8, clipped 95-100", "temperature_C": "normal mean 36.8, SD 0.25, clipped 36.0-37.5"},
      "warning": "Not trained on real patient data. Anomaly means statistically unusual to this synthetic training distribution, not a diagnosis."
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Vital anomaly model saved:", MODEL_PATH)
    print("Training report:", REPORT_PATH)
    print("Samples:", n, "(synthetic only; no clinical validation)")

if __name__ == "__main__": main()
