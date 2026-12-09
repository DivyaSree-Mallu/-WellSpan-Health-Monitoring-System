# WellSpan — local research dashboard
Login-free student prototype. Use fictional data only. No connected hardware, no clinical validation. The new dashboard uses the original SQLite database and saved Isolation Forest, scaler and Random Forest artifacts. Original source remains in legacy and the original uploaded ZIP remains unchanged. The new HTTP backend uses Python's standard library instead of Flask because Flask installation was blocked in the build environment. It binds to localhost only; do not expose publicly.

## Windows setup
Install Python 3.11–3.13, extract the ZIP, open a terminal in WellSpan, then run `python -m pip install -r requirements.txt` and `python -m backend.server`. Open http://127.0.0.1:8000. Alternatively double-click setup.bat then run.bat. No login. Select the fictional demo patient, enter values and click Analyze. Results are stored per patient. CSV example is in datasets. ECG waveform requires wfdb; classifier artifact is missing. Original training scripts remain under ml; consult their code before retraining. The original global readings/alerts tables are retained but not attributed to patients.

## Architecture
Browser HTML/CSS/JS → local JSON HTTP API → SQLite and original joblib models. `backend/schema.sql` reuses the original patient tables. `frontend/index.html` is the responsive UI. `ml/` contains original training scripts and models; `datasets/` contains synthetic mobility data; MIT-BIH folder contains original research recordings. `legacy/` holds original Python source for reference, not the new entry point.

## API
GET /api/patients; POST /api/patients (code,name,age); GET /api/history?patient_id=ID; POST /api/analyze/vitals (patient_id,heart_rate,spo2,temperature); POST /api/analyze/mobility (patient_id and seven features from example CSV); POST /api/analyze/platform (patient_id,zone1–zone4,pulses,ppr,circumference,voltage,current,mode,occupancy); POST /api/ack (patient_id,id,note); POST /api/csv (csv text); GET /api/ecg?record=100. JSON responses and errors.

## Testing
Run `python -m unittest discover -s tests -v`. See TEST_REPORT.txt for executed tests. Browser visual/responsive testing and ECG waveform execution were not performed; wfdb installation blocked by network. No ECG prediction is claimed. Staff assignment and authentication intentionally not exposed in login-free UI. Legacy global readings are not migrated to individual patients. Mobility accuracy 98.44% is the original synthetic test report, not clinical accuracy. Pressure and voltage alerts are prototype rules. No clinical decisions should rely on these outputs.

## Reference-style interface
The opening Prediction page uses selectable Vital Signs and Mobility cards, sample loading, quick fill, clear and same-page results. Sidebar links open model information, glossary, reported synthetic performance, decision interpretation, patient management, platform monitoring, ECG and history. No login; local fictional data only.

Chart update: six PNG charts generated from existing fitted models and original synthetic split. Rebuild with pip install matplotlib then python ml/build_charts.py. Browser visual testing not performed.

Prediction result cards: mobility confidence ring, vital signed score, local feature sensitivity relative to standardized training mean (not SHAP). Existing charts retained.

## Plain-language results
The result panel explains detected patterns, input influence, and next steps. Technical scores remain in expandable details. No clinical risk percentages are inferred.

Health status highlight: illustrative adult resting rules, separate from ML; not a diagnosis. Oxygen <=92 or temperature <35 triggers urgent guidance; other out-of-range readings or model anomalies trigger consultation guidance. Individual targets vary.
