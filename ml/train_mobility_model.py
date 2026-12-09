"""Train a demonstration MPU6050 mobility/activity classifier.

IMPORTANT: The dataset is synthetically generated for software testing and education.
It is not real human movement data and must not be used for fall detection or clinical decisions.
Replace this dataset with ethically collected, labelled MPU6050 windows before research claims.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "datasets"
MODEL_DIR = BASE / "ml" / "saved_model"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = DATA_DIR / "mpu6050_mobility_synthetic.csv"
MODEL_PATH = MODEL_DIR / "mobility_activity_classifier.joblib"
REPORT_PATH = MODEL_DIR / "mobility_training_report.json"
FEATURES = ["accel_mean_g", "accel_std_g", "accel_peak_g", "gyro_mean_dps", "gyro_std_dps", "tilt_deg", "jerk_rms"]
CLASSES = ["stationary", "walking", "wheelchair_movement", "sudden_motion"]


def generate_dataset(n_per_class=1800, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    # Distribution parameters are illustrative only; generated classes are not real measurements.
    params = {
        "stationary": ((1.00, .025, 1.05, 1.8, 1.0, 3.0, .025), (.025,.012,.04,.8,.5,1.8,.015)),
        "walking": ((1.12, .20, 1.55, 24, 10, 8, .22), (.12,.07,.25,7,4,4,.09)),
        "wheelchair_movement": ((1.04, .10, 1.28, 13, 6, 5, .11), (.07,.04,.15,4,2.5,2.5,.05)),
        "sudden_motion": ((1.30, .38, 2.15, 42, 20, 20, .55), (.18,.12,.4,12,7,8,.2)),
    }
    for label in CLASSES:
        means, sds = params[label]
        values = rng.normal(np.array(means), np.array(sds), size=(n_per_class, len(FEATURES)))
        # Keep physical features in reasonable non-negative ranges for the synthetic demo.
        values[:, 0] = np.clip(values[:, 0], .5, 2.5)
        values[:, 1] = np.clip(values[:, 1], 0, 1.5)
        values[:, 2] = np.clip(values[:, 2], .5, 4)
        values[:, 3] = np.clip(values[:, 3], 0, 120)
        values[:, 4] = np.clip(values[:, 4], 0, 60)
        values[:, 5] = np.clip(values[:, 5], 0, 60)
        values[:, 6] = np.clip(values[:, 6], 0, 2)
        for row in values:
            rows.append(dict(zip(FEATURES, row)) | {"activity": label, "data_origin": "SYNTHETIC_DEMO"})
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.to_csv(CSV_PATH, index=False)
    return df


def main():
    df = generate_dataset()
    X, y = df[FEATURES], df["activity"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=250, max_depth=16, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    report = {
        "model": "RandomForestClassifier", "task": "MPU6050 movement/activity class demonstration",
        "features": FEATURES, "classes": CLASSES, "dataset": str(CSV_PATH.relative_to(BASE)),
        "data_origin": "SYNTHETIC_DEMO_ONLY", "samples": len(df), "train_samples": len(X_train), "test_samples": len(X_test),
        "accuracy": float(accuracy_score(y_test, pred)),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=CLASSES).tolist(),
        "warning": "Metrics measure performance on synthetic data only; they do not establish real-world mobility or fall-detection performance."
    }
    joblib.dump({"model": model, "features": FEATURES, "classes": CLASSES, "data_origin": "SYNTHETIC_DEMO_ONLY"}, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Synthetic mobility dataset:", CSV_PATH)
    print("Saved model:", MODEL_PATH)
    print("Held-out synthetic test accuracy:", round(report["accuracy"], 4))
    print("Report:", REPORT_PATH)
    print("WARNING: replace synthetic data with labelled sensor data before making real-world claims.")

if __name__ == "__main__":
    main()
