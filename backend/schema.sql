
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
        