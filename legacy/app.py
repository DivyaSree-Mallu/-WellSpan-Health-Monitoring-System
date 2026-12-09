from flask import Flask, jsonify, request, send_from_directory, session, redirect, url_for
import sqlite3, random, json, re
import numpy as np
import joblib
from datetime import datetime, timedelta
from functools import wraps
import os, secrets
from werkzeug.security import generate_password_hash, check_password_hash
from pathlib import Path
try:
    from ml.inspect_ecg import get_record_names, inspect_record
    ECG_IMPORT_ERROR = None
except Exception as exc:  # e.g. wfdb not installed or ml/ folder missing
    ECG_IMPORT_ERROR = f"ECG support unavailable: {exc}"
    def get_record_names(): raise RuntimeError(ECG_IMPORT_ERROR)
    def inspect_record(*a, **k): raise RuntimeError(ECG_IMPORT_ERROR)
    print("WARNING:", ECG_IMPORT_ERROR)

BASE = Path(__file__).resolve().parent
DB = BASE / "wellspan.db"
ML_DIR = BASE / "ml" / "saved_model"
ECG_ML_MODEL = ML_DIR / "ecg_beat_classifier.joblib"
VITAL_ML_MODEL = ML_DIR / "vital_anomaly_detector.joblib"
VITAL_ML_SCALER = ML_DIR / "vital_scaler.joblib"
ML_REPORT = ML_DIR / "training_report.json"
app = Flask(__name__, static_folder="frontend", static_url_path="")
# Set WELLSPAN_SECRET_KEY and WELLSPAN_ADMIN_PASSWORD in the environment for any non-demo use.
app.secret_key = os.environ.get("WELLSPAN_SECRET_KEY") or secrets.token_hex(32)
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_SECURE=os.environ.get("WELLSPAN_COOKIE_SECURE", "0") == "1", PERMANENT_SESSION_LIFETIME=timedelta(hours=8), MAX_CONTENT_LENGTH=5 * 1024 * 1024)
DEVICE_API_TOKEN = os.environ.get("WELLSPAN_DEVICE_TOKEN", "")

ROLE_PERMISSIONS = {
    "admin": {"read", "acknowledge", "predict", "generate", "manage_users", "ingest"},
    "doctor": {"read", "predict"},
    "nurse": {"read", "acknowledge"},
    "patient": set(),  # Legacy Flask endpoints are not patient-scoped; patients use the scoped Streamlit portal.
}
def require_permission(permission):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            user = session.get("user")
            if not user:
                return jsonify(error="Authentication required", login_required=True), 401
            if permission not in ROLE_PERMISSIONS.get(user.get("role"), set()):
                return jsonify(error="Your role is not permitted to perform this action"), 403
            return fn(*args, **kwargs)
        return wrapped
    return decorate

@app.before_request
def protect_pages_and_apis():
    # Keep the login page and login/logout/current-user endpoints accessible without a session.
    allowed = {"login_page", "auth_login", "auth_logout", "auth_me", "health"}
    endpoint = request.endpoint
    if endpoint in allowed or request.path.startswith("/assets/"):
        return None
    if endpoint is None:
        return None
    if not session.get("user"):
        if request.path.startswith("/api/"):
            return jsonify(error="Authentication required", login_required=True), 401
        return redirect(url_for("login_page"))
    return None

SENSORS = [
 {"id":"max30102","name":"MAX30102","category":"Vitals","metric":"Heart rate / SpO₂","location":"Wrist / finger module","description":"Optical sensor demo for pulse and estimated SpO₂."},
 {"id":"ecg","name":"ECG acquisition","category":"Cardiac","metric":"ECG waveform","location":"ECG electrodes","description":"Simulated waveform only; real ECG requires suitable acquisition hardware."},
 {"id":"temperature","name":"Temperature sensor","category":"Vitals","metric":"Body temperature","location":"Temperature probe","description":"Demo temperature readings; real sensors require calibration."},
 {"id":"pressure-matrix","name":"Pressure matrix","category":"Posture","metric":"Pressure distribution","location":"Seat / support surface","description":"Demo pressure zones; real system needs calibration and zone mapping."},
 {"id":"occupancy","name":"Occupancy sensor","category":"Safety","metric":"Patient presence","location":"Seat / bed surface","description":"Simulated patient-presence state."},
 {"id":"mpu6050","name":"MPU6050","category":"Motion","metric":"Motion / tilt","location":"Platform frame","description":"Simulated accelerometer/gyroscope data."},
 {"id":"encoders","name":"Wheel encoders","category":"Mobility","metric":"Wheel rotation","location":"Drive wheels","description":"Simulated wheel speed; real conversion depends on wheel and encoder."},
 {"id":"current-voltage","name":"Current / voltage","category":"Power","metric":"Power telemetry","location":"Power subsystem","description":"Simulated electrical telemetry."},
 {"id":"gateway","name":"Device gateway","category":"Connectivity","metric":"Backend connection","location":"Local network","description":"Local Flask backend connection status."}
]

def connect():
    c=sqlite3.connect(DB); c.row_factory=sqlite3.Row; return c

def init_db():
    with connect() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS readings(
          id INTEGER PRIMARY KEY AUTOINCREMENT, sensor_id TEXT, metric TEXT,
          value REAL, unit TEXT, recorded_at TEXT, source TEXT DEFAULT 'SIMULATED');
        CREATE INDEX IF NOT EXISTS idx_reading_sensor ON readings(sensor_id, id);
        CREATE TABLE IF NOT EXISTS alerts(
          id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT UNIQUE, severity TEXT,
          title TEXT, detail TEXT, created_at TEXT, acknowledged INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS users(
          id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL,
          full_name TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('admin','doctor','nurse','patient')),
          password_hash TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
          created_at TEXT NOT NULL);
        """)
        # Safe additive migration: preserve existing readings and alerts.
        admin_password = os.environ.get("WELLSPAN_ADMIN_PASSWORD", "ChangeMe123!")
        defaults = [
          ("admin", "WellSpan Administrator", "admin", admin_password),
          ("doctor", "Demo Doctor", "doctor", "DoctorDemo123!"),
          ("nurse", "Demo Nurse", "nurse", "NurseDemo123!"),
          ("patient", "Demo Patient", "patient", "PatientDemo123!")]
        for username, full_name, role, password in defaults:
            if not c.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
                c.execute("INSERT INTO users(username,full_name,role,password_hash,created_at) VALUES(?,?,?,?,?)",
                          (username, full_name, role, generate_password_hash(password), datetime.now().isoformat(timespec="seconds")))
        if c.execute("SELECT COUNT(*) FROM readings").fetchone()[0] == 0:
            now=datetime.now()
            for i in range(12):
                stamp=(now-timedelta(minutes=(11-i)*5)).isoformat(timespec="seconds")
                for sid,metric,val,unit in [
                    ("max30102","heartRate",round(random.uniform(72,84),1),"BPM"),
                    ("max30102","spo2",round(random.uniform(97,99),1),"%"),
                    ("temperature","temperature",round(random.uniform(36.5,37.1),1),"°C")]:
                    c.execute("INSERT INTO readings(sensor_id,metric,value,unit,recorded_at) VALUES(?,?,?,?,?)",(sid,metric,val,unit,stamp))
        if c.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 0:
            c.executemany("INSERT INTO alerts(code,severity,title,detail,created_at) VALUES(?,?,?,?,?)",[
                ("AL-102","Warning","Pressure imbalance detected","Demo event: pressure is concentrated in one zone. Validate with real sensor readings.",datetime.now().isoformat(timespec="seconds")),
                ("AL-101","Info","Routine sensor check completed","Demo event: configured endpoints responded.",datetime.now().isoformat(timespec="seconds"))])

def latest(sid,metric):
    with connect() as c:
        r=c.execute("SELECT value,unit,recorded_at FROM readings WHERE sensor_id=? AND metric=? ORDER BY id DESC LIMIT 1",(sid,metric)).fetchone()
    return dict(r) if r else None

def trends():
    with connect() as c:
        rows=c.execute("""SELECT recorded_at,
        MAX(CASE WHEN metric='heartRate' THEN value END) heartRate,
        MAX(CASE WHEN metric='spo2' THEN value END) spo2,
        MAX(CASE WHEN metric='temperature' THEN value END) temperature
        FROM readings GROUP BY recorded_at ORDER BY recorded_at DESC LIMIT 30""").fetchall()
    return [{"time":r["recorded_at"][11:16],"recordedAt":r["recorded_at"],"heartRate":r["heartRate"],"spo2":r["spo2"],"temperature":r["temperature"]} for r in reversed(rows)]

def sensor_list():
    result=[]
    for s in SENSORS:
        reading="Demo data"; value=None; unit=""
        if s["id"]=="max30102":
            h=latest("max30102","heartRate"); o=latest("max30102","spo2")
            if h and o: reading=f'{h["value"]:g} BPM · {o["value"]:g}% SpO₂'; value=h["value"]; unit="BPM"
        elif s["id"]=="temperature":
            t=latest("temperature","temperature")
            if t: reading=f'{t["value"]:g} °C'; value=t["value"]; unit="°C"
        else:
            reading={"ecg":"Simulated waveform","pressure-matrix":"Balanced · demo zones","occupancy":"Occupied · demo",
                     "mpu6050":"Tilt 2.1° · demo","encoders":"12 RPM · demo","current-voltage":"12.1 V · 0.8 A · demo","gateway":"Connected"}[s["id"]]
        result.append({**s,"status":"Online","reading":reading,"value":value,"unit":unit})
    return result

def alert_list():
    with connect() as c: rows=c.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT 50").fetchall()
    return [{"id":r["code"],"severity":r["severity"],"title":r["title"],"detail":r["detail"],"time":r["created_at"],"acknowledged":bool(r["acknowledged"])} for r in rows]

@app.get("/login")
def login_page(): return send_from_directory(app.static_folder, "login.html")

@app.get("/")
def home(): return send_from_directory(app.static_folder,"index.html")

@app.post("/api/auth/login")
def auth_login():
    body=request.get_json(silent=True) or request.form
    username=str(body.get("username", "")).strip().lower()
    password=str(body.get("password", ""))
    with connect() as c:
        row=c.execute("SELECT id,username,full_name,role,password_hash,active FROM users WHERE username=?",(username,)).fetchone()
    if not row or not row["active"] or not check_password_hash(row["password_hash"], password):
        return jsonify(error="Invalid username or password"), 401
    session.clear(); session.permanent=True
    session["user"]={"id":row["id"],"username":row["username"],"full_name":row["full_name"],"role":row["role"]}
    return jsonify(status="ok", user=session["user"])

@app.post("/api/auth/logout")
def auth_logout():
    session.clear()
    return jsonify(status="logged_out")

@app.get("/api/auth/me")
def auth_me():
    user=session.get("user")
    if not user: return jsonify(authenticated=False), 401
    return jsonify(authenticated=True,user=user,permissions=sorted(ROLE_PERMISSIONS.get(user["role"],set())))

@app.get("/api/admin/users")
@require_permission("manage_users")
def admin_list_users():
    with connect() as c:
        rows=c.execute("SELECT id,username,full_name,role,active,created_at FROM users ORDER BY id").fetchall()
    return jsonify(users=[dict(r) for r in rows])

@app.post("/api/admin/users")
@require_permission("manage_users")
def admin_create_user():
    body=request.get_json(silent=True) or {}
    username=str(body.get("username", "")).strip().lower()
    full_name=str(body.get("full_name", "")).strip()
    role=str(body.get("role", "")).strip().lower()
    password=str(body.get("password", ""))
    if not re.fullmatch(r"[a-z0-9_.-]{3,40}", username): return jsonify(error="Username must be 3-40 characters: letters, digits, dot, underscore or hyphen"),400
    if not full_name or role not in ROLE_PERMISSIONS or len(password)<12: return jsonify(error="Provide full_name, valid role, and a password of at least 12 characters"),400
    try:
        with connect() as c:
            c.execute("INSERT INTO users(username,full_name,role,password_hash,created_at) VALUES(?,?,?,?,?)",
                      (username,full_name,role,generate_password_hash(password),datetime.now().isoformat(timespec="seconds")))
    except sqlite3.IntegrityError: return jsonify(error="Username already exists"),409
    return jsonify(status="created",username=username,role=role),201

@app.patch("/api/admin/users/<int:user_id>")
@require_permission("manage_users")
def admin_update_user(user_id):
    body=request.get_json(silent=True) or {}
    with connect() as c:
        row=c.execute("SELECT id,username,role FROM users WHERE id=?",(user_id,)).fetchone()
        if not row: return jsonify(error="User not found"),404
        if row["username"]==session["user"]["username"] and body.get("active") is False:
            return jsonify(error="You cannot deactivate your own account"),400
        if "active" in body: c.execute("UPDATE users SET active=? WHERE id=?",(1 if body["active"] else 0,user_id))
        if body.get("password"):
            if len(str(body["password"]))<12: return jsonify(error="Password must be at least 12 characters"),400
            c.execute("UPDATE users SET password_hash=? WHERE id=?",(generate_password_hash(str(body["password"])),user_id))
    return jsonify(status="updated")

@app.post("/api/device/readings")
def ingest_device_reading():
    # Device integration endpoint: configure a random WELLSPAN_DEVICE_TOKEN before connecting hardware.
    token=request.headers.get("X-Device-Token", "")
    if not DEVICE_API_TOKEN or not secrets.compare_digest(token, DEVICE_API_TOKEN):
        return jsonify(error="Device ingestion is disabled or the device token is invalid"),401
    body=request.get_json(silent=True) or {}
    sid=str(body.get("sensor_id", "")); metric=str(body.get("metric", "")); unit=str(body.get("unit", ""))
    try: value=float(body.get("value"))
    except (TypeError,ValueError): return jsonify(error="value must be numeric"),400
    allowed={("max30102","heartRate"):"BPM",("max30102","spo2"):"%",("temperature","temperature"):"°C"}
    if (sid,metric) not in allowed: return jsonify(error="Unsupported sensor_id/metric combination"),400
    expected_unit = allowed[(sid,metric)]
    if not unit: unit=expected_unit
    if unit != expected_unit: return jsonify(error=f"Invalid unit for {metric}; expected {expected_unit}"),400
    ranges = {("max30102","heartRate"):(20,250), ("max30102","spo2"):(50,100), ("temperature","temperature"):(25,45)}
    low, high = ranges[(sid,metric)]
    if not np.isfinite(value) or not low <= value <= high:
        return jsonify(error=f"value must be finite and between {low} and {high} {expected_unit}"),400
    stamp=datetime.now().isoformat(timespec="seconds")
    with connect() as c:
        c.execute("INSERT INTO readings(sensor_id,metric,value,unit,recorded_at,source) VALUES(?,?,?,?,?,?)",(sid,metric,value,unit,stamp,"HARDWARE_API"))
    return jsonify(status="stored",source="HARDWARE_API",sensor_id=sid,metric=metric,value=value,unit=unit,recorded_at=stamp),201

@app.get("/api/health")
def health(): return jsonify(status="ok",service="WellSpan SQLite backend",database=DB.name)

@app.get("/api/dashboard")
@require_permission("read")
def dashboard():
    h=latest("max30102","heartRate"); o=latest("max30102","spo2"); t=latest("temperature","temperature")
    with connect() as c:
        n=c.execute("SELECT COUNT(*) FROM alerts WHERE acknowledged=0").fetchone()[0]
        samples=c.execute("SELECT COUNT(DISTINCT recorded_at) FROM readings").fetchone()[0]
    return jsonify(summary={"heartRate":h["value"] if h else None,"spo2":o["value"] if o else None,
      "temperature":t["value"] if t else None,"alerts":n,"storedSamples":samples},
      sensors=sensor_list(),alerts=alert_list(),trends=trends())

@app.get("/api/sensors")
@require_permission("read")
def sensors(): return jsonify(sensor_list())

@app.get("/api/sensors/<sid>")
@require_permission("read")
def sensor_detail(sid):
    s=next((x for x in sensor_list() if x["id"]==sid),None)
    if not s: return jsonify(error="Sensor not found"),404
    with connect() as c:
        rows=c.execute("SELECT metric,value,unit,recorded_at,source FROM readings WHERE sensor_id=? ORDER BY id DESC LIMIT 10",(sid,)).fetchall()
    s["recentReadings"]=[dict(r) for r in rows]
    s["lastUpdated"]=rows[0]["recorded_at"] if rows else datetime.now().isoformat(timespec="seconds")
    s["dataSource"]="SQLite database · simulated data"
    return jsonify(s)

@app.get("/api/alerts")
@require_permission("read")
def alerts(): return jsonify(alert_list())

@app.post("/api/alerts/<code>/acknowledge")
@require_permission("acknowledge")
def acknowledge(code):
    with connect() as c:
        cur=c.execute("UPDATE alerts SET acknowledged=1 WHERE code=?",(code,))
    if cur.rowcount==0: return jsonify(error="Alert not found"),404
    return jsonify(status="acknowledged",id=code)

@app.get("/api/trends")
@require_permission("read")
def trend_api(): return jsonify(trends())

@app.post("/api/demo/generate")
@require_permission("generate")
def generate():
    stamp=datetime.now().isoformat(timespec="seconds")
    values={"heartRate":(round(random.uniform(72,86),1),"BPM"),
            "spo2":(round(random.uniform(97,99),1),"%"),
            "temperature":(round(random.uniform(36.5,37.1),1),"°C")}
    with connect() as c:
        for metric,(value,unit) in values.items():
            sid="temperature" if metric=="temperature" else "max30102"
            c.execute("INSERT INTO readings(sensor_id,metric,value,unit,recorded_at) VALUES(?,?,?,?,?)",(sid,metric,value,unit,stamp))
    return jsonify(status="saved",recordedAt=stamp,readings={k:v[0] for k,v in values.items()}),201

# ---------------- ECG Dataset API ----------------

@app.get("/api/ecg/records")
@require_permission("read")
def ecg_records():
    """List available MIT-BIH ECG recordings."""
    try:
        records = get_record_names()
        return jsonify({
            "count": len(records),
            "records": records
        })
    except Exception as exc:
        app.logger.exception("Unable to list ECG recordings")
        return jsonify({"error": str(exc)}), 500


@app.get("/api/ecg/records/<record_name>")
@require_permission("read")
def ecg_record_detail(record_name):
    """Return a short ECG signal and its beat annotations."""
    try:
        result = inspect_record(record_name, duration_seconds=10)

        return jsonify({
            "record_name": result["record_name"],
            "sampling_frequency": result["sampling_frequency"],
            "channel_names": result["channel_names"],
            "units": result["units"],
            "duration_seconds": result["duration_seconds"],
            "signal": result["signal"].tolist(),
            "annotations": result["annotations"]
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Unable to load ECG recording")
        return jsonify({
            "error": "Unable to load this ECG recording. Check the dataset files."
        }), 500


# ---------------- Trained ML model APIs ----------------
def ml_artifacts_status():
    report = {}
    if ML_REPORT.exists():
        try: report = json.loads(ML_REPORT.read_text(encoding="utf-8"))
        except Exception: report = {}
    return {
        "trained": ECG_ML_MODEL.exists() and VITAL_ML_MODEL.exists() and VITAL_ML_SCALER.exists(),
        "ecgModelReady": ECG_ML_MODEL.exists(),
        "vitalModelReady": VITAL_ML_MODEL.exists() and VITAL_ML_SCALER.exists(),
        "report": report,
        "trainingCommand": "python -m ml.train_models",
        "warning": "Educational prototype only; not for diagnosis or clinical decisions."
    }

@app.get("/api/ml/status")
@require_permission("read")
def ml_status():
    return jsonify(ml_artifacts_status())

@app.get("/api/ml/vitals/predict")
@require_permission("predict")
def ml_vitals_predict():
    if not VITAL_ML_MODEL.exists() or not VITAL_ML_SCALER.exists():
        return jsonify(error="Vital-sign model is not trained yet. Run: python -m ml.train_models"), 503
    h=latest("max30102","heartRate"); o=latest("max30102","spo2"); t=latest("temperature","temperature")
    if not all([h,o,t]): return jsonify(error="A heart-rate, SpO₂ or temperature reading is missing."), 422
    values=[float(h["value"]),float(o["value"]),float(t["value"])]
    model=joblib.load(VITAL_ML_MODEL); scaler=joblib.load(VITAL_ML_SCALER)
    row=np.asarray([values],dtype=float)
    prediction=int(model.predict(scaler.transform(row))[0])
    score=float(model.decision_function(scaler.transform(row))[0])
    return jsonify({"model":"IsolationForest","prediction":"anomaly" if prediction==-1 else "within_training_pattern",
        "isAnomaly":prediction==-1,"anomalyScore":round(score,5),
        "features":{"heartRate_BPM":values[0],"spo2_percent":values[1],"temperature_C":values[2]},
        "dataSource":"latest readings in SQLite; current project data is simulated",
        "interpretation":"Statistical outlier relative to synthetic training data; not a medical diagnosis."})

@app.post("/api/ml/ecg/predict")
@require_permission("predict")
def ml_ecg_predict():
    if not ECG_ML_MODEL.exists():
        return jsonify(error="ECG model is not trained yet. Run: python -m ml.train_models"), 503
    body=request.get_json(silent=True) or {}
    record_name=str(body.get("record_name", "100"))
    try:
        # Load the full selected record once; the ECG monitor itself still displays a short window.
        record_path=str(BASE / "mit-bih-arrhythmia-database-1.0.0" / record_name)
        import wfdb
        record=wfdb.rdrecord(record_path, channels=[0])
        signal=np.asarray(record.p_signal[:,0],dtype=float)
        fs=float(record.fs)
        before,after=int(.25*fs),int(.45*fs)
        pack=joblib.load(ECG_ML_MODEL); model=pack["model"]; n=int(pack["window_samples"])
        # Predict on annotated beat locations from the selected MIT-BIH record.
        ann=wfdb.rdann(record_path,"atr")
        from scipy.signal import resample
        known_normal={'N','L','R','e','j'}; known_abnormal={'A','a','J','S','V','E','F','/','f','Q','?'}
        predictions=[]
        for sample,symbol in zip(ann.sample,ann.symbol):
            start,end=int(sample)-before,int(sample)+after
            if start<0 or end>len(signal): continue
            beat=signal[start:end]
            if len(beat)==0 or np.std(beat)<1e-7: continue
            beat=(beat-np.mean(beat))/(np.std(beat)+1e-8)
            features=resample(beat,n).reshape(1,-1)
            pred=int(model.predict(features)[0]); probs=model.predict_proba(features)[0]
            predictions.append({"time_seconds":round(float(sample/fs),3),"symbol":symbol,
                "prediction":"abnormal-pattern beat" if pred==1 else "normal-pattern beat",
                "abnormalProbability":round(float(probs[list(model.classes_).index(1)]),4) if 1 in model.classes_ else 0.0,
                "annotationGroup":"normal" if symbol in known_normal else ("abnormal" if symbol in known_abnormal else "other")})
        abnormal=sum(p["prediction"]=="abnormal-pattern beat" for p in predictions)
        return jsonify({"record_name":record_name,"model":"RandomForestClassifier","beatsEvaluated":len(predictions),
            "predictedAbnormalBeats":abnormal,"predictedNormalBeats":len(predictions)-abnormal,
            "predictions":predictions[:300],"truncated":len(predictions)>300,
            "warning":"Research/demo classification only. Predictions can be wrong and are not a diagnosis."})
    except ValueError as exc:
        return jsonify(error=str(exc)),400
    except Exception as exc:
        app.logger.exception("ECG ML prediction failed")
        return jsonify(error=f"ECG prediction failed: {exc}"),500


init_db()

if __name__=="__main__":
    print("SQLite database:",DB)
    app.run(host="127.0.0.1",port=5000,debug=False)
