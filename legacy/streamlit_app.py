"""WellSpan Streamlit demonstration portal.

Patient data are isolated by patient_id in new tables. Seeded records and sensor readings
are synthetic demonstration data. Do not enter real patient information into this prototype.
"""
from pathlib import Path
from datetime import datetime, timedelta
import os, sqlite3, secrets, json
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from werkzeug.security import check_password_hash, generate_password_hash

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "wellspan.db"
MODEL_DIR = BASE / "ml" / "saved_model"
MOBILITY_MODEL_PATH = MODEL_DIR / "mobility_activity_classifier.joblib"
VITAL_MODEL_PATH = MODEL_DIR / "vital_anomaly_detector.joblib"
VITAL_SCALER_PATH = MODEL_DIR / "vital_scaler.joblib"
REPORT_PATH = MODEL_DIR / "training_report.json"
MOBILITY_REPORT_PATH = MODEL_DIR / "mobility_training_report.json"
MOBILITY_FEATURES = ["accel_mean_g", "accel_std_g", "accel_peak_g", "gyro_mean_dps", "gyro_std_dps", "tilt_deg", "jerk_rms"]
ROLES = {"admin", "doctor", "nurse", "patient"}

st.set_page_config(page_title="WellSpan | Health & Mobility Monitor", page_icon="🩺", layout="wide")


def connect():
    con = sqlite3.connect(DB_PATH, timeout=20)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con


def init_db():
    with connect() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users (
          id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL,
          full_name TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('admin','doctor','nurse','patient')),
          password_hash TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS patients (
          id INTEGER PRIMARY KEY AUTOINCREMENT, patient_code TEXT UNIQUE NOT NULL,
          full_name TEXT NOT NULL, age INTEGER, sex TEXT, notes TEXT DEFAULT '',
          linked_user_id INTEGER UNIQUE, created_at TEXT NOT NULL,
          FOREIGN KEY(linked_user_id) REFERENCES users(id) ON DELETE SET NULL
        );
        CREATE TABLE IF NOT EXISTS patient_vitals (
          id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER NOT NULL,
          heart_rate REAL, spo2 REAL, temperature REAL, recorded_at TEXT NOT NULL,
          source TEXT NOT NULL DEFAULT 'SYNTHETIC_DEMO',
          FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_patient_vitals_time ON patient_vitals(patient_id, recorded_at);
        CREATE TABLE IF NOT EXISTS mobility_readings (
          id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER NOT NULL,
          accel_mean_g REAL NOT NULL, accel_std_g REAL NOT NULL, accel_peak_g REAL NOT NULL,
          gyro_mean_dps REAL NOT NULL, gyro_std_dps REAL NOT NULL, tilt_deg REAL NOT NULL,
          jerk_rms REAL NOT NULL, predicted_activity TEXT, recorded_at TEXT NOT NULL,
          source TEXT NOT NULL DEFAULT 'SYNTHETIC_DEMO',
          FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS patient_ecg_events (
          id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER NOT NULL,
          record_name TEXT, model_label TEXT, abnormal_beats INTEGER, total_beats INTEGER,
          recorded_at TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'MIT_BIH_RESEARCH_DATASET',
          FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS patient_assignments (
          user_id INTEGER NOT NULL, patient_id INTEGER NOT NULL, assigned_by INTEGER,
          assigned_at TEXT NOT NULL, PRIMARY KEY(user_id, patient_id),
          FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
          FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE CASCADE,
          FOREIGN KEY(assigned_by) REFERENCES users(id) ON DELETE SET NULL
        );
        CREATE INDEX IF NOT EXISTS idx_assignments_user ON patient_assignments(user_id, patient_id);
        CREATE TABLE IF NOT EXISTS sensor_events (
          id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER NOT NULL,
          sensor_type TEXT NOT NULL, payload_json TEXT NOT NULL,
          recorded_at TEXT NOT NULL, source TEXT NOT NULL,
          FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_sensor_events_patient_time ON sensor_events(patient_id, recorded_at);
        CREATE TABLE IF NOT EXISTS safety_alerts (
          id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER NOT NULL,
          category TEXT NOT NULL, severity TEXT NOT NULL, message TEXT NOT NULL,
          created_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'OPEN',
          acknowledged_by INTEGER, acknowledged_at TEXT, resolution_notes TEXT DEFAULT '',
          FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE CASCADE,
          FOREIGN KEY(acknowledged_by) REFERENCES users(id) ON DELETE SET NULL
        );
        CREATE TABLE IF NOT EXISTS platform_state (
          id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER NOT NULL,
          mode TEXT NOT NULL CHECK(mode IN ('wheelchair','bed','transfer','general')),
          changed_by INTEGER, changed_at TEXT NOT NULL,
          FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE CASCADE,
          FOREIGN KEY(changed_by) REFERENCES users(id) ON DELETE SET NULL
        );
        CREATE TABLE IF NOT EXISTS audit_events (
          id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER,
          action TEXT NOT NULL, entity_type TEXT NOT NULL, entity_id TEXT,
          details TEXT DEFAULT '', created_at TEXT NOT NULL,
          FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
        );
        """)
        defaults = [
          ("admin", "WellSpan Administrator", "admin", os.getenv("WELLSPAN_ADMIN_PASSWORD", "ChangeMe123!")),
          ("doctor", "Demo Doctor", "doctor", "DoctorDemo123!"),
          ("nurse", "Demo Nurse", "nurse", "NurseDemo123!"),
          ("patient", "Demo Patient", "patient", "PatientDemo123!")]
        for username, full_name, role, password in defaults:
            if not c.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone():
                c.execute("INSERT INTO users(username,full_name,role,password_hash,created_at) VALUES(?,?,?,?,?)",
                          (username, full_name, role, generate_password_hash(password), datetime.now().isoformat(timespec="seconds")))
        # Demo patient records and readings are created only if absent. They are clearly marked synthetic.
        demos = [
          ("WS-P001", "Demo Patient One", 64, "Female", "Example record; synthetic readings only", "patient"),
          ("WS-P002", "Demo Patient Two", 58, "Male", "Example record; synthetic readings only", None),
          ("WS-P003", "Demo Patient Three", 71, "Female", "Example record; synthetic readings only", None),
        ]
        for code, name, age, sex, notes, username in demos:
            if not c.execute("SELECT id FROM patients WHERE patient_code=?", (code,)).fetchone():
                linked = c.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone() if username else None
                c.execute("INSERT INTO patients(patient_code,full_name,age,sex,notes,linked_user_id,created_at) VALUES(?,?,?,?,?,?,?)",
                          (code, name, age, sex, notes, linked["id"] if linked else None, datetime.now().isoformat(timespec="seconds")))
        # Seed explicit, least-privilege demo assignments only when absent.
        # Admin remains the only role with unfiltered directory access.
        demo_user_ids = {r["username"]: r["id"] for r in c.execute("SELECT id,username FROM users WHERE username IN ('doctor','nurse','admin')").fetchall()}
        demo_patient_ids = {r["patient_code"]: r["id"] for r in c.execute("SELECT id,patient_code FROM patients WHERE patient_code IN ('WS-P001','WS-P002','WS-P003')").fetchall()}
        assignment_pairs = [("doctor", "WS-P001"), ("doctor", "WS-P002"), ("nurse", "WS-P001"), ("nurse", "WS-P003")]
        for uname, pcode in assignment_pairs:
            if uname in demo_user_ids and pcode in demo_patient_ids:
                c.execute("INSERT OR IGNORE INTO patient_assignments(user_id,patient_id,assigned_by,assigned_at) VALUES(?,?,?,?)",
                          (demo_user_ids[uname], demo_patient_ids[pcode], demo_user_ids.get("admin"), datetime.now().isoformat(timespec="seconds")))
        if c.execute("SELECT COUNT(*) FROM patient_vitals").fetchone()[0] == 0:
            rng = np.random.default_rng(17)
            patients = c.execute("SELECT id FROM patients ORDER BY id").fetchall()
            now = datetime.now()
            for patient in patients:
                for i in range(24):
                    c.execute("INSERT INTO patient_vitals(patient_id,heart_rate,spo2,temperature,recorded_at,source) VALUES(?,?,?,?,?,?)",
                      (patient["id"], round(float(rng.normal(78, 6)), 1), round(float(np.clip(rng.normal(97.7,.7),94,100)),1), round(float(rng.normal(36.8,.2)),1), (now-timedelta(minutes=(23-i)*15)).isoformat(timespec="seconds"), "SYNTHETIC_DEMO"))
        if c.execute("SELECT COUNT(*) FROM mobility_readings").fetchone()[0] == 0:
            rng = np.random.default_rng(23)
            pats = c.execute("SELECT id FROM patients ORDER BY id").fetchall()
            now = datetime.now()
            profiles = [(1.0,.03,1.05,2,1,3,.03,"stationary"), (1.1,.2,1.5,23,9,8,.2,"walking"), (1.04,.1,1.25,13,6,5,.1,"wheelchair_movement")]
            for pidx, patient in enumerate(pats):
                for i in range(20):
                    m = profiles[(i + pidx) % len(profiles)]
                    vals = [max(0,float(rng.normal(m[j], [0.02,0.01,0.03,1,0.5,1,.01][j]))) for j in range(7)]
                    c.execute("INSERT INTO mobility_readings(patient_id,accel_mean_g,accel_std_g,accel_peak_g,gyro_mean_dps,gyro_std_dps,tilt_deg,jerk_rms,predicted_activity,recorded_at,source) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                       (patient["id"], *vals, m[7], (now-timedelta(minutes=(19-i)*10)).isoformat(timespec="seconds"), "SYNTHETIC_DEMO"))


def current_user():
    return st.session_state.get("user")


def login_screen():
    st.title("🩺 WellSpan")
    st.subheader("Patient-specific health and mobility monitoring")
    st.info("Educational prototype. All seeded patient readings are synthetic demo data; not for diagnosis or care decisions.")
    with st.form("login_form"):
        username = st.text_input("Username").strip().lower()
        password = st.text_input("Password", type="password")
        go = st.form_submit_button("Sign in", use_container_width=True)
    if go:
        with connect() as c:
            row = c.execute("SELECT id,username,full_name,role,password_hash,active FROM users WHERE username=?", (username,)).fetchone()
        if row and row["active"] and check_password_hash(row["password_hash"], password):
            st.session_state.user = {"id": row["id"], "username": row["username"], "full_name": row["full_name"], "role": row["role"]}
            st.rerun()
        st.error("Invalid username/password or inactive account.")
    with st.expander("Local demo accounts"):
        st.code("Admin: admin / ChangeMe123!\nDoctor: doctor / DoctorDemo123!\nNurse: nurse / NurseDemo123!\nPatient: patient / PatientDemo123!")
        st.caption("Change demo passwords before any deployment beyond a local classroom demonstration.")


def patient_rows(user):
    """Return only patients the current role is allowed to access."""
    with connect() as c:
        if user["role"] == "admin":
            rows = c.execute("SELECT * FROM patients ORDER BY patient_code").fetchall()
        elif user["role"] == "patient":
            rows = c.execute("SELECT p.* FROM patients p WHERE p.linked_user_id=? ORDER BY p.patient_code", (user["id"],)).fetchall()
        elif user["role"] in {"doctor", "nurse"}:
            rows = c.execute("SELECT p.* FROM patients p JOIN patient_assignments a ON a.patient_id=p.id WHERE a.user_id=? ORDER BY p.patient_code", (user["id"],)).fetchall()
        else:
            rows = []
    return [dict(r) for r in rows]


def can_edit(user):
    return user["role"] == "admin"


def load_model(path):
    try:
        return joblib.load(path) if path.exists() else None
    except Exception as exc:
        st.warning(f"Could not load {path.name}: {exc}")
        return None


def main_app(user):
    st.sidebar.title("WellSpan")
    st.sidebar.write(f"**{user['full_name']}**")
    st.sidebar.caption(f"Role: {user['role'].title()}")
    if st.sidebar.button("Sign out"):
        st.session_state.pop("user", None)
        st.rerun()
    st.title("WellSpan — Patient Health & Mobility Monitoring")
    st.caption("Streamlit deployment interface • patient-linked records • ECG/vital/mobility ML lab")
    patients = patient_rows(user)
    if not patients:
        st.warning("No patient record is linked to this account. Ask the administrator to link a patient record.")
        if can_edit(user):
            admin_patient_tools()
        return
    choices = {f"{p['patient_code']} — {p['full_name']}": p for p in patients}
    selected_label = st.selectbox("Select patient record", list(choices))
    patient = choices[selected_label]
    pid = patient["id"]
    t1, t2, t3, t4, t5, t6 = st.tabs(["Overview", "Vital Signs", "Mobility / MPU6050", "ML Lab & New Data Test", "Platform & Alerts", "Patient Records"])
    with t1:
        with connect() as c:
            vit = c.execute("SELECT * FROM patient_vitals WHERE patient_id=? ORDER BY recorded_at DESC LIMIT 1", (pid,)).fetchone()
            mob = c.execute("SELECT * FROM mobility_readings WHERE patient_id=? ORDER BY recorded_at DESC LIMIT 1", (pid,)).fetchone()
            counts = {"vitals": c.execute("SELECT COUNT(*) FROM patient_vitals WHERE patient_id=?", (pid,)).fetchone()[0], "mobility": c.execute("SELECT COUNT(*) FROM mobility_readings WHERE patient_id=?", (pid,)).fetchone()[0], "ecg": c.execute("SELECT COUNT(*) FROM patient_ecg_events WHERE patient_id=?", (pid,)).fetchone()[0]}
        st.subheader(patient["full_name"])
        st.caption(f"Patient code: {patient['patient_code']} · Source labels are stored per reading.")
        cols = st.columns(4)
        cols[0].metric("Heart rate", f"{vit['heart_rate']:.1f} BPM" if vit else "—")
        cols[1].metric("SpO₂", f"{vit['spo2']:.1f}%" if vit else "—")
        cols[2].metric("Temperature", f"{vit['temperature']:.1f} °C" if vit else "—")
        cols[3].metric("Latest mobility label", mob["predicted_activity"] if mob else "—")
        st.write({"Vital records": counts["vitals"], "Mobility records": counts["mobility"], "ECG prediction records": counts["ecg"]})
        if vit and vit["source"] == "SYNTHETIC_DEMO": st.warning("This patient's seeded readings are synthetic demonstration values.")
    with t2:
        st.subheader("Patient-specific vital-sign history")
        with connect() as c: df = pd.read_sql_query("SELECT recorded_at,heart_rate,spo2,temperature,source FROM patient_vitals WHERE patient_id=? ORDER BY recorded_at", c, params=(pid,))
        if not df.empty:
            st.line_chart(df.set_index("recorded_at")[["heart_rate", "spo2", "temperature"]])
            st.dataframe(df.tail(50), use_container_width=True, hide_index=True)
        if user["role"] in {"admin", "doctor", "nurse"}:
            with st.expander("Add a new vital-sign reading"):
                with st.form("add_vital"):
                    hr = st.number_input("Heart rate (BPM)", 20.0, 250.0, 78.0)
                    spo2 = st.number_input("SpO₂ (%)", 50.0, 100.0, 98.0)
                    temp = st.number_input("Temperature (°C)", 25.0, 45.0, 36.8)
                    source = st.selectbox("Data source", ["MANUALLY_ENTERED_DEMO", "DEVICE_INGESTION_TEST"])
                    save = st.form_submit_button("Save reading")
                if save:
                    with connect() as c: c.execute("INSERT INTO patient_vitals(patient_id,heart_rate,spo2,temperature,recorded_at,source) VALUES(?,?,?,?,?,?)", (pid,hr,spo2,temp,datetime.now().isoformat(timespec="seconds"),source))
                    st.success("Reading saved to this patient only."); st.rerun()
    with t3:
        st.subheader("MPU6050 movement features")
        with connect() as c: dfm = pd.read_sql_query("SELECT recorded_at,accel_mean_g,accel_std_g,accel_peak_g,gyro_mean_dps,gyro_std_dps,tilt_deg,jerk_rms,predicted_activity,source FROM mobility_readings WHERE patient_id=? ORDER BY recorded_at", c, params=(pid,))
        if not dfm.empty:
            st.line_chart(dfm.set_index("recorded_at")[["accel_mean_g", "accel_std_g", "gyro_mean_dps", "tilt_deg"]])
            st.dataframe(dfm.tail(50), use_container_width=True, hide_index=True)
        st.info("The classifier estimates broad movement classes from window-level features. It is not a validated fall detector.")
        if user["role"] in {"admin", "doctor", "nurse"}:
            with st.expander("Enter a new MPU6050 feature window and classify it"):
                vals = {}
                defaults = {"accel_mean_g":1.0,"accel_std_g":.05,"accel_peak_g":1.1,"gyro_mean_dps":3.0,"gyro_std_dps":1.5,"tilt_deg":4.0,"jerk_rms":.05}
                with st.form("new_mobility"):
                    cols = st.columns(3)
                    for i, feature in enumerate(MOBILITY_FEATURES):
                        with cols[i%3]: vals[feature] = st.number_input(feature, min_value=0.0, value=float(defaults[feature]), key="mob_"+feature)
                    save_mob = st.form_submit_button("Predict and save mobility window")
                if save_mob:
                    bundle = load_model(MOBILITY_MODEL_PATH)
                    if not bundle: st.error("Mobility model not found. Run train_models.bat or python -m ml.train_mobility_model first.")
                    else:
                        pred = str(bundle["model"].predict(pd.DataFrame([vals], columns=MOBILITY_FEATURES))[0])
                        with connect() as c: c.execute("INSERT INTO mobility_readings(patient_id,accel_mean_g,accel_std_g,accel_peak_g,gyro_mean_dps,gyro_std_dps,tilt_deg,jerk_rms,predicted_activity,recorded_at,source) VALUES(?,?,?,?,?,?,?,?,?,?,?)", (pid,*[vals[k] for k in MOBILITY_FEATURES],pred,datetime.now().isoformat(timespec="seconds"),"USER_ENTERED_TEST"))
                        st.success(f"Predicted class: **{pred}** (experimental model). Saved to selected patient record."); st.rerun()
    with t4:
        st.subheader("Models and testing on unseen data")
        mob_report = json.loads(MOBILITY_REPORT_PATH.read_text()) if MOBILITY_REPORT_PATH.exists() else None
        vital_report = {}
        if REPORT_PATH.exists():
            try: vital_report = json.loads(REPORT_PATH.read_text())
            except Exception: pass
        if not vital_report.get("vitals") and (MODEL_DIR / "vital_training_report.json").exists():
            try: vital_report = {"vitals": json.loads((MODEL_DIR / "vital_training_report.json").read_text())}
            except Exception: pass
        a,b,c = st.columns(3)
        a.metric("Mobility model", "Ready" if MOBILITY_MODEL_PATH.exists() else "Not trained")
        b.metric("Vital anomaly model", "Ready" if VITAL_MODEL_PATH.exists() and VITAL_SCALER_PATH.exists() else "Not trained")
        c.metric("ECG model", "Ready" if (MODEL_DIR/"ecg_beat_classifier.joblib").exists() else "Train with MIT-BIH dataset")
        if mob_report:
            st.write("**Mobility held-out synthetic test accuracy:**", f"{mob_report.get('accuracy',0):.3f}")
            st.warning("This score is from a synthetic test split, not real-world patient data. It must not be presented as real sensor accuracy.")
        if vital_report.get("vitals"):
            st.write("**Vital model data origin:**", vital_report["vitals"].get("training_data", "see training report"))
        st.markdown("#### Test a new mobility CSV")
        st.write("Upload CSV with columns: " + ", ".join(MOBILITY_FEATURES) + ". The file is scored row-by-row and is not saved unless you choose to save a row below.")
        upload = st.file_uploader("Upload unseen mobility feature rows (.csv)", type=["csv"], key="mob_csv")
        if upload is not None:
            try:
                test_df = pd.read_csv(upload)
                missing = [x for x in MOBILITY_FEATURES if x not in test_df.columns]
                if missing: st.error("Missing columns: " + ", ".join(missing))
                elif len(test_df) > 10000: st.error("CSV exceeds the 10,000-row demo limit.")
                else:
                    numeric = test_df[MOBILITY_FEATURES].apply(pd.to_numeric, errors="coerce")
                    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
                        st.error("Required feature columns must contain finite numeric values; missing/non-numeric values are not accepted.")
                    else:
                        test_df[MOBILITY_FEATURES] = numeric
                        bundle = load_model(MOBILITY_MODEL_PATH)
                        if bundle:
                            test_df["predicted_activity"] = bundle["model"].predict(test_df[MOBILITY_FEATURES])
                            if hasattr(bundle["model"], "predict_proba"):
                                test_df["model_confidence"] = bundle["model"].predict_proba(test_df[MOBILITY_FEATURES]).max(axis=1).round(3)
                            st.dataframe(test_df, use_container_width=True, hide_index=True)
                            st.download_button("Download predictions CSV", test_df.to_csv(index=False).encode(), "wellspan_mobility_predictions.csv", "text/csv")
            except Exception as e: st.error(f"Could not read/test CSV: {e}")
        st.markdown("#### Test new ECG beat-window data (CSV)")
        st.write("The ECG classifier expects one normalized beat window per row with 252 numeric columns, matching the resampled MIT-BIH training window. Do not upload identifiers or personal data.")
        ecg_upload = st.file_uploader("Upload ECG beat-window CSV", type=["csv"], key="ecg_csv")
        if ecg_upload is not None:
            try:
                ecg_df = pd.read_csv(ecg_upload)
                ecg_bundle = load_model(MODEL_DIR / "ecg_beat_classifier.joblib")
                if ecg_bundle is None:
                    st.error("ECG model not found. Train it with python -m ml.train_models first.")
                elif ecg_df.shape[1] != int(ecg_bundle.get("window_samples", 252)):
                    st.error(f"Expected {ecg_bundle.get('window_samples', 252)} numeric columns per beat; received {ecg_df.shape[1]}.")
                else:
                    ecg_values = ecg_df.apply(pd.to_numeric, errors="coerce")
                    if ecg_values.isna().any().any():
                        st.error("ECG CSV must contain only numeric beat-window values.")
                    else:
                        labels = ecg_bundle["model"].predict(ecg_values.to_numpy(dtype=float))
                        out = ecg_df.copy()
                        out["predicted_class"] = ["Normal-pattern beat" if int(x)==0 else "Abnormal-pattern beat" for x in labels]
                        st.dataframe(out.head(100), use_container_width=True, hide_index=True)
                        abnormal = int((labels == 1).sum())
                        st.write({"beats_evaluated": int(len(labels)), "predicted_abnormal_pattern_beats": abnormal, "predicted_normal_pattern_beats": int(len(labels)-abnormal)})
                        st.warning("Research/demo classification only. The output is not a diagnosis and must not be used for care decisions.")
                        if st.button("Save ECG prediction summary to selected patient", key="save_ecg_summary"):
                            with connect() as c:
                                c.execute("INSERT INTO patient_ecg_events(patient_id,record_name,model_label,abnormal_beats,total_beats,recorded_at,source) VALUES(?,?,?,?,?,?,?)", (pid, "uploaded_beat_windows.csv", "ECG beat-window classification", abnormal, int(len(labels)), datetime.now().isoformat(timespec="seconds"), "USER_UPLOADED_TEST_DATA"))
                            st.success("Summary saved to the selected patient's record.")
            except Exception as e:
                st.error(f"Could not process ECG CSV: {e}")
        st.markdown("#### Test a new vital-sign row")
        hr_new = st.number_input("Test heart rate (BPM)", 20.0, 250.0, 118.0, key="new_hr")
        spo2_new = st.number_input("Test SpO₂ (%)", 50.0, 100.0, 92.0, key="new_spo2")
        temp_new = st.number_input("Test temperature (°C)", 25.0, 45.0, 38.1, key="new_temp")
        if st.button("Run vital anomaly model"):
            model = load_model(VITAL_MODEL_PATH); scaler = load_model(VITAL_SCALER_PATH)
            if model and scaler:
                row = np.array([[hr_new, spo2_new, temp_new]], dtype=float)
                label = int(model.predict(scaler.transform(row))[0])
                score = float(model.decision_function(scaler.transform(row))[0])
                st.write({"model_output": "Statistically unusual to synthetic training distribution" if label == -1 else "Not flagged by this model", "decision_score": round(score, 4)})
                st.warning("This output is not a diagnosis and must not be used to make care decisions.")
            else: st.error("Vital model files missing. Run the training script first.")
        st.markdown("#### ECG model status")
        if (MODEL_DIR/"ecg_beat_classifier.joblib").exists():
            st.success("ECG model file found. ECG training/evaluation details are in ml/saved_model/training_report.json.")
            st.caption("ECG model is a beat-level MIT-BIH research classifier. Use the existing Flask ECG endpoint for waveform-record predictions.")
        else: st.info("Train ECG model using python -m ml.train_models (requires wfdb and MIT-BIH .hea/.dat/.atr files).")
    with t5:
        st.subheader("Platform configuration, multi-sensor events & safety alerts")
        st.caption("Manual/software demonstration inputs only. No physical sensors are connected in this phase.")
        with connect() as c:
            current_mode_row = c.execute("SELECT mode FROM platform_state WHERE patient_id=? ORDER BY id DESC LIMIT 1", (pid,)).fetchone()
        current_mode = current_mode_row["mode"] if current_mode_row else "general"
        mode_options = ["wheelchair", "bed", "transfer", "general"]
        chosen_mode = st.selectbox("Assistive-platform mode", mode_options, index=mode_options.index(current_mode))
        if user["role"] == "admin" and st.button("Save platform mode", key="save_platform_mode"):
            stamp = datetime.now().isoformat(timespec="seconds")
            with connect() as c:
                c.execute("INSERT INTO platform_state(patient_id,mode,changed_by,changed_at) VALUES(?,?,?,?)", (pid, chosen_mode, user["id"], stamp))
                c.execute("INSERT INTO audit_events(user_id,action,entity_type,entity_id,details,created_at) VALUES(?,?,?,?,?,?)", (user["id"], "platform_mode_changed", "patient", str(pid), chosen_mode, stamp))
            st.success("Mode saved to history; previous observations were preserved.")
            st.rerun()
        with connect() as c:
            mode_history = c.execute("SELECT mode,changed_at FROM platform_state WHERE patient_id=? ORDER BY id DESC LIMIT 10", (pid,)).fetchall()
        if mode_history: st.dataframe(pd.DataFrame([dict(x) for x in mode_history]), use_container_width=True, hide_index=True)

        if user["role"] in {"admin", "doctor", "nurse"}:
            st.markdown("#### Pressure-matrix demonstration")
            st.caption("Enter relative zone values; the example imbalance rule is configurable and is not a clinical pressure-injury assessment.")
            with st.form("pressure_matrix_form"):
                pc = st.columns(4)
                pressure = [pc[i].number_input(f"Zone {i+1}", min_value=0.0, max_value=1000.0, value=[30.0, 28.0, 35.0, 22.0][i], key=f"pressure_zone_{i}") for i in range(4)]
                save_pressure = st.form_submit_button("Save pressure matrix")
            if save_pressure:
                stamp = datetime.now().isoformat(timespec="seconds")
                payload = {f"zone_{i+1}": float(v) for i, v in enumerate(pressure)}
                with connect() as c:
                    c.execute("INSERT INTO sensor_events(patient_id,sensor_type,payload_json,recorded_at,source) VALUES(?,?,?,?,?)", (pid, "pressure_matrix", json.dumps(payload), stamp, "MANUAL_DEMO"))
                    if min(pressure) > 0 and max(pressure) / min(pressure) >= 2.0:
                        c.execute("INSERT INTO safety_alerts(patient_id,category,severity,message,created_at) VALUES(?,?,?,?,?)", (pid, "pressure_imbalance", "WARNING", "Demonstration rule: maximum pressure zone is at least 2x the minimum non-zero zone.", stamp))
                st.success("Pressure-matrix event saved.")
                st.bar_chart(pd.Series(payload))

            st.markdown("#### Occupancy, wheel encoder and electrical telemetry")
            with st.form("other_sensor_form"):
                occ = st.selectbox("Occupancy state", ["occupied", "unoccupied", "unknown"])
                pulses = st.number_input("Raw wheel-encoder pulse count", min_value=0, max_value=100000000, value=0, step=1)
                ppr = st.number_input("Pulses per revolution (0 = not calibrated)", min_value=0, max_value=1000000, value=0, step=1)
                circumference = st.number_input("Wheel circumference in metres (0 = not calibrated)", min_value=0.0, max_value=10.0, value=0.0)
                voltage = st.number_input("Voltage (V)", min_value=0.0, max_value=1000.0, value=12.0)
                current = st.number_input("Current (A)", min_value=0.0, max_value=1000.0, value=0.5)
                save_other = st.form_submit_button("Save sensor events")
            if save_other:
                stamp = datetime.now().isoformat(timespec="seconds")
                wheel = {"raw_pulses": int(pulses), "pulses_per_revolution": int(ppr), "wheel_circumference_m": float(circumference), "derived_distance_m": (float(pulses) / float(ppr) * float(circumference)) if ppr > 0 and circumference > 0 else None}
                with connect() as c:
                    for kind, payload in [("occupancy", {"state": occ}), ("wheel_encoder", wheel), ("electrical", {"voltage_V": float(voltage), "current_A": float(current)})]:
                        c.execute("INSERT INTO sensor_events(patient_id,sensor_type,payload_json,recorded_at,source) VALUES(?,?,?,?,?)", (pid, kind, json.dumps(payload), stamp, "MANUAL_DEMO"))
                    if voltage > 0 and voltage < 10:
                        c.execute("INSERT INTO safety_alerts(patient_id,category,severity,message,created_at) VALUES(?,?,?,?,?)", (pid, "low_voltage_demo", "WARNING", "Demonstration threshold: voltage below 10 V; configure this threshold for the actual device.", stamp))
                st.success("Occupancy, raw encoder and electrical events saved. Distance remains unavailable until calibration values are supplied.")

        with connect() as c:
            events = c.execute("SELECT sensor_type,payload_json,recorded_at,source FROM sensor_events WHERE patient_id=? ORDER BY id DESC LIMIT 30", (pid,)).fetchall()
            if user["role"] == "admin":
                alert_rows = c.execute("SELECT id,category,severity,message,created_at,status FROM safety_alerts WHERE patient_id=? ORDER BY id DESC LIMIT 50", (pid,)).fetchall()
            else:
                alert_rows = c.execute("SELECT id,category,severity,message,created_at,status FROM safety_alerts WHERE patient_id=? ORDER BY id DESC LIMIT 50", (pid,)).fetchall()
        st.markdown("#### Recent multi-sensor events")
        if events:
            st.dataframe(pd.DataFrame([{**dict(x), "payload_json": x["payload_json"]} for x in events]), use_container_width=True, hide_index=True)
        else: st.info("No platform sensor events saved yet.")
        st.markdown("#### Patient-specific safety alerts")
        if alert_rows:
            st.dataframe(pd.DataFrame([dict(x) for x in alert_rows]), use_container_width=True, hide_index=True)
            open_alerts = [dict(x) for x in alert_rows if x["status"] == "OPEN"]
            if open_alerts and user["role"] in {"admin", "nurse"}:
                alert_labels = {f"#{x['id']} · {x['category']} · {x['created_at']}": x for x in open_alerts}
                selected_alert = st.selectbox("Open alert to acknowledge", list(alert_labels), key="ack_alert_select")
                note = st.text_input("Acknowledgement/resolution note", key="ack_alert_note")
                if st.button("Acknowledge alert", key="ack_safety_alert"):
                    chosen = alert_labels[selected_alert]
                    stamp = datetime.now().isoformat(timespec="seconds")
                    with connect() as c:
                        c.execute("UPDATE safety_alerts SET status='ACKNOWLEDGED',acknowledged_by=?,acknowledged_at=?,resolution_notes=? WHERE id=? AND patient_id=? AND status='OPEN'", (user["id"], stamp, note[:500], chosen["id"], pid))
                        c.execute("INSERT INTO audit_events(user_id,action,entity_type,entity_id,details,created_at) VALUES(?,?,?,?,?,?)", (user["id"], "alert_acknowledged", "safety_alert", str(chosen["id"]), note[:500], stamp))
                    st.success("Alert acknowledged and audit event recorded.")
                    st.rerun()
        else: st.info("No safety alerts for this patient.")

    with t6:
        st.subheader("Patient record registry")
        permitted_ids = [p["id"] for p in patients]
        if user["role"] == "admin":
            with connect() as c: all_rows = c.execute("SELECT p.patient_code,p.full_name,p.age,p.sex,p.notes,u.username AS linked_username,p.created_at FROM patients p LEFT JOIN users u ON p.linked_user_id=u.id ORDER BY p.patient_code").fetchall()
        elif permitted_ids:
            marks = ",".join("?" for _ in permitted_ids)
            with connect() as c: all_rows = c.execute(f"SELECT p.patient_code,p.full_name,p.age,p.sex,p.notes,u.username AS linked_username,p.created_at FROM patients p LEFT JOIN users u ON p.linked_user_id=u.id WHERE p.id IN ({marks}) ORDER BY p.patient_code", permitted_ids).fetchall()
        else: all_rows = []
        st.dataframe(pd.DataFrame([dict(x) for x in all_rows]), use_container_width=True, hide_index=True)
        st.caption("Directory visibility is restricted to the signed-in patient's own record, explicitly assigned doctor/nurse records, or all records for administrators.")
        if can_edit(user): admin_patient_tools()


def admin_patient_tools():
    st.markdown("### Admin: create a patient record")
    with st.form("new_patient"):
        code = st.text_input("Unique patient code", value="WS-P004").strip().upper()
        name = st.text_input("Patient display name")
        age = st.number_input("Age", 0, 120, 50)
        sex = st.selectbox("Sex", ["Not specified", "Female", "Male", "Other"])
        notes = st.text_area("Notes (demo only; do not enter real sensitive information)")
        patient_users = ["(not linked)"]
        with connect() as c:
            patient_users += [r["username"] for r in c.execute("SELECT username FROM users WHERE role='patient' AND active=1 ORDER BY username").fetchall()]
        linked = st.selectbox("Link to patient login", patient_users)
        submit = st.form_submit_button("Create patient record")
    if submit:
        if not code or not name: st.error("Patient code and display name are required.")
        else:
            with connect() as c:
                user_row = c.execute("SELECT id FROM users WHERE username=?", (linked,)).fetchone() if linked != "(not linked)" else None
                try:
                    c.execute("INSERT INTO patients(patient_code,full_name,age,sex,notes,linked_user_id,created_at) VALUES(?,?,?,?,?,?,?)", (code,name,int(age),sex,notes,user_row["id"] if user_row else None,datetime.now().isoformat(timespec="seconds")))
                    st.success("Patient record created. Refresh the page to select it.")
                except sqlite3.IntegrityError as e: st.error(f"Could not create record: patient code or linked login may already be used. {e}")
    st.markdown("### Admin: assign patients to doctors and nurses")
    with connect() as c:
        staff = c.execute("SELECT id,username,role FROM users WHERE role IN ('doctor','nurse') AND active=1 ORDER BY username").fetchall()
        patient_list = c.execute("SELECT id,patient_code,full_name FROM patients ORDER BY patient_code").fetchall()
    if staff and patient_list:
        with st.form("patient_assignment_form"):
            staff_labels = {f"{r['username']} ({r['role']})": dict(r) for r in staff}
            patient_labels = {f"{r['patient_code']} — {r['full_name']}": dict(r) for r in patient_list}
            staff_choice = st.selectbox("Staff account", list(staff_labels))
            patient_choice = st.selectbox("Patient record", list(patient_labels))
            assign_submit = st.form_submit_button("Grant patient assignment")
        if assign_submit:
            stamp = datetime.now().isoformat(timespec="seconds")
            staff_row, patient_row = staff_labels[staff_choice], patient_labels[patient_choice]
            with connect() as c:
                c.execute("INSERT OR IGNORE INTO patient_assignments(user_id,patient_id,assigned_by,assigned_at) VALUES(?,?,?,?)", (staff_row["id"], patient_row["id"], st.session_state.user["id"], stamp))
                c.execute("INSERT INTO audit_events(user_id,action,entity_type,entity_id,details,created_at) VALUES(?,?,?,?,?,?)", (st.session_state.user["id"], "patient_assignment_granted", "patient", str(patient_row["id"]), staff_row["username"], stamp))
            st.success("Assignment saved. Staff access is limited to assigned patients.")
        with connect() as c:
            assignment_rows = c.execute("SELECT u.username,u.role,p.patient_code,p.full_name,a.assigned_at FROM patient_assignments a JOIN users u ON u.id=a.user_id JOIN patients p ON p.id=a.patient_id ORDER BY u.username,p.patient_code").fetchall()
        if assignment_rows: st.dataframe(pd.DataFrame([dict(x) for x in assignment_rows]), use_container_width=True, hide_index=True)

    st.markdown("### Admin: create a user account")
    with st.form("new_user"):
        uname = st.text_input("New username").strip().lower()
        fullname = st.text_input("Full name")
        role = st.selectbox("Role", ["doctor", "nurse", "patient", "admin"])
        pw = st.text_input("Temporary password (minimum 12 characters)", type="password")
        add_user = st.form_submit_button("Create account")
    if add_user:
        if len(pw) < 12: st.error("Use a temporary password with at least 12 characters.")
        elif not uname or not fullname: st.error("Username and full name are required.")
        else:
            try:
                with connect() as c: c.execute("INSERT INTO users(username,full_name,role,password_hash,created_at) VALUES(?,?,?,?,?)", (uname,fullname,role,generate_password_hash(pw),datetime.now().isoformat(timespec="seconds")))
                st.success("User created. For patient access, link this patient account to a patient record.")
            except sqlite3.IntegrityError: st.error("That username already exists.")


init_db()
if not current_user():
    login_screen()
else:
    main_app(current_user())
