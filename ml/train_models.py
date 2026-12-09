"""Train educational WellSpan ECG and vital-sign ML models.

ECG: binary beat classifier trained from MIT-BIH beat annotations, with record-level split.
Vitals: IsolationForest trained on synthetic plausible vital-sign data because the project's
SQLite history contains only a small number of simulated, mostly normal samples.
These models are demonstrations, not medical devices or diagnostic tools.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from scipy.signal import resample
import wfdb

BASE = Path(__file__).resolve().parent.parent
DATASET = BASE / 'mit-bih-arrhythmia-database-1.0.0'
MODEL_DIR = BASE / 'ml' / 'saved_model'
MODEL_DIR.mkdir(parents=True, exist_ok=True)
ECG_MODEL = MODEL_DIR / 'ecg_beat_classifier.joblib'
VITAL_MODEL = MODEL_DIR / 'vital_anomaly_detector.joblib'
VITAL_SCALER = MODEL_DIR / 'vital_scaler.joblib'
REPORT = MODEL_DIR / 'training_report.json'

# Common MIT-BIH beat labels grouped into a practical binary teaching target.
NORMAL = {'N', 'L', 'R', 'e', 'j'}
ABNORMAL = {'A', 'a', 'J', 'S', 'V', 'E', 'F', '/', 'f', 'Q', '?'}
WINDOW_SAMPLES = 252  # resampled beat window, approximately 0.7 seconds


def beat_dataset():
    X, y, groups = [], [], []
    skipped = 0
    for hp in sorted(DATASET.glob('*.hea')):
        name = hp.stem
        if not (DATASET / f'{name}.dat').exists() or not (DATASET / f'{name}.atr').exists():
            continue
        try:
            record = wfdb.rdrecord(str(DATASET / name), channels=[0])
            ann = wfdb.rdann(str(DATASET / name), 'atr')
            signal = np.asarray(record.p_signal[:, 0], dtype=np.float32)
            fs = float(record.fs)
            before, after = int(0.25 * fs), int(0.45 * fs)
            for sample, symbol in zip(ann.sample, ann.symbol):
                if symbol in NORMAL:
                    label = 0
                elif symbol in ABNORMAL:
                    label = 1
                else:
                    continue
                start, end = int(sample) - before, int(sample) + after
                if start < 0 or end > len(signal):
                    continue
                beat = signal[start:end]
                if not np.isfinite(beat).all() or np.std(beat) < 1e-7:
                    continue
                beat = (beat - np.mean(beat)) / (np.std(beat) + 1e-8)
                X.append(resample(beat, WINDOW_SAMPLES).astype(np.float32))
                y.append(label)
                groups.append(name)
        except Exception as exc:
            skipped += 1
            warnings.warn(f'Skipping ECG record {name}: {exc}')
    if not X or len(set(y)) < 2:
        raise RuntimeError('Could not create both normal and abnormal ECG beat classes. Check MIT-BIH .hea/.dat/.atr files and wfdb installation.')
    return np.asarray(X), np.asarray(y), np.asarray(groups), skipped


def train_ecg():
    X, y, groups, skipped = beat_dataset()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    model = RandomForestClassifier(n_estimators=180, max_depth=18, min_samples_leaf=2,
                                   class_weight='balanced_subsample', n_jobs=-1, random_state=42)
    model.fit(X[train_idx], y[train_idx])
    pred = model.predict(X[test_idx])
    report = {
        'model': 'RandomForestClassifier', 'task': 'binary ECG beat classification',
        'target': {'0': 'normal beat (MIT-BIH symbols N/L/R/e/j)', '1': 'abnormal/other annotated beat'},
        'feature_window_samples_after_resampling': WINDOW_SAMPLES,
        'total_beats': int(len(y)), 'normal_beats': int((y == 0).sum()),
        'abnormal_beats': int((y == 1).sum()), 'record_count': int(len(set(groups))),
        'train_beats': int(len(train_idx)), 'test_beats': int(len(test_idx)),
        'train_records': sorted(set(groups[train_idx])), 'test_records': sorted(set(groups[test_idx])),
        'skipped_records': int(skipped), 'accuracy': float(accuracy_score(y[test_idx], pred)),
        'precision_abnormal': float(precision_score(y[test_idx], pred, zero_division=0)),
        'recall_abnormal': float(recall_score(y[test_idx], pred, zero_division=0)),
        'f1_abnormal': float(f1_score(y[test_idx], pred, zero_division=0)),
        'confusion_matrix_labels_0_1': confusion_matrix(y[test_idx], pred, labels=[0,1]).tolist(),
        'warning': 'Research/demo model only. Binary label is not a clinical diagnosis; results depend on dataset and record-level split.'
    }
    model.fit(X, y)  # final model trained on all annotated records after evaluation
    joblib.dump({'model': model, 'window_samples': WINDOW_SAMPLES, 'classes': {0:'Normal beat',1:'Abnormal-pattern beat'}}, ECG_MODEL)
    return report


def train_vitals():
    # Synthetic normal training population; not real patient data. IsolationForest learns
    # multivariate relationships across HR, SpO2 and temperature, then scores new readings.
    rng = np.random.default_rng(42)
    n = 8000
    normal = np.column_stack([
        np.clip(rng.normal(78, 9, n), 52, 110),
        np.clip(rng.normal(97.8, 0.8, n), 95, 100),
        np.clip(rng.normal(36.8, 0.25, n), 36.0, 37.5),
    ])
    scaler = StandardScaler().fit(normal)
    model = IsolationForest(n_estimators=250, contamination=0.04, random_state=42, n_jobs=-1)
    model.fit(scaler.transform(normal))
    joblib.dump(model, VITAL_MODEL)
    joblib.dump(scaler, VITAL_SCALER)
    return {
        'model': 'IsolationForest', 'task': 'multivariate vital-sign anomaly detection',
        'features': ['heartRate_BPM', 'spo2_percent', 'temperature_C'],
        'training_samples': n, 'training_data': 'synthetic normal-range demonstration data',
        'contamination_parameter': 0.04,
        'normal_generation_ranges': {'heartRate_BPM': 'normal distribution mean 78, SD 9, clipped 52–110', 'spo2_percent': 'normal distribution mean 97.8, SD 0.8, clipped 95–100', 'temperature_C': 'normal distribution mean 36.8, SD 0.25, clipped 36.0–37.5'},
        'warning': 'Not trained on real patient data. Anomaly means statistically unusual to this synthetic training distribution, not a diagnosis.'
    }


def main():
    print('Training WellSpan ML models...')
    ecg_report = train_ecg()
    vital_report = train_vitals()
    report = {'ecg': ecg_report, 'vitals': vital_report}
    REPORT.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('\nECG evaluation (record-level holdout):')
    for k in ['total_beats','normal_beats','abnormal_beats','record_count','accuracy','precision_abnormal','recall_abnormal','f1_abnormal']:
        print(f'  {k}: {ecg_report[k]}')
    print('\nVital model: IsolationForest trained on 8000 synthetic normal samples.')
    print(f'Model files saved in: {MODEL_DIR}')
    print('Report saved to:', REPORT)
    print('\nIMPORTANT: educational prototype only; not for diagnosis or care decisions.')

if __name__ == '__main__':
    main()
