from pathlib import Path
from contextlib import contextmanager
import sqlite3,json,math,csv,io,os
from datetime import datetime,timezone
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
import numpy as np,pandas as pd,joblib
from backend.demo_session import PUBLIC_DEMO, get_session, session_cookie
from contextvars import ContextVar
from threading import RLock
DEMO_LOCK = RLock()
SESSION_DB = ContextVar("SESSION_DB", default=None)
ROOT=Path(__file__).resolve().parents[1]; DB=ROOT/'wellspan.db'; MODELS=ROOT/'ml/saved_model'
FEATURES=['accel_mean_g','accel_std_g','accel_peak_g','gyro_mean_dps','gyro_std_dps','tilt_deg','jerk_rms']
def stamp(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
@contextmanager
def connect():
 c=sqlite3.connect(SESSION_DB.get() or DB); c.row_factory=sqlite3.Row; c.execute('PRAGMA foreign_keys=ON')
 if PUBLIC_DEMO: c.execute('PRAGMA max_page_count=1024')
 try:
  with c: yield c
 finally: c.close()
def init():
 with connect() as c:
  c.executescript((ROOT/'backend/schema.sql').read_text()); c.execute('CREATE TABLE IF NOT EXISTS analysis_results(id INTEGER PRIMARY KEY,patient_id INTEGER NOT NULL,kind TEXT,result TEXT,recorded_at TEXT, FOREIGN KEY(patient_id) REFERENCES patients(id))'); c.execute("INSERT OR IGNORE INTO patients(patient_code,full_name,notes,created_at) VALUES('DEMO-001','Demo Patient','Synthetic demonstration only',?)",(stamp(),))
def nums(d,keys,limits):
 out=[]
 for k,(lo,hi) in zip(keys,limits):
  v=float(d[k]);
  if not math.isfinite(v) or not lo<=v<=hi: raise ValueError(f'Invalid {k}: expected {lo} to {hi}')
  out.append(v)
 return out
def mobility(rows):
 m=joblib.load(MODELS/'mobility_activity_classifier.joblib')['model']; x=pd.DataFrame(rows,columns=FEATURES); return [{'prediction':str(p),'model_confidence':round(float(q.max()),4),'probabilities':{str(c):round(float(a),5) for c,a in zip(m.classes_,q)}} for p,q in zip(m.predict(x),m.predict_proba(x))]
def analyze(kind,d):
 with connect() as c:
  pid=int(d['patient_id']); t=stamp()
  if not c.execute('SELECT id FROM patients WHERE id=?',(pid,)).fetchone(): raise ValueError('Unknown patient')
  def alert(category,message): c.execute('INSERT INTO safety_alerts(patient_id,category,severity,message,created_at) VALUES(?,?,?,?,?)',(pid,category,'WARNING',message,t))
  if kind=='vitals':
   v=nums(d,['heart_rate','spo2','temperature'],[(1,300),(0,100),(20,50)]); m=joblib.load(MODELS/'vital_anomaly_detector.joblib'); s=joblib.load(MODELS/'vital_scaler.joblib'); x=s.transform([v]); anomaly=int(m.predict(x)[0])==-1; r={'prediction':'Statistical anomaly' if anomaly else 'Within training pattern','score':round(float(m.decision_function(x)[0]),5),'model':'Isolation Forest'}; c.execute('INSERT INTO patient_vitals(patient_id,heart_rate,spo2,temperature,recorded_at,source) VALUES(?,?,?,?,?,?)',(pid,*v,t,'MANUAL_DEMO'))
   effects={}
   for i,key in enumerate(['heart_rate','spo2','temperature']):
    baseline=x.copy(); baseline[0,i]=0.0
    effects[key]=round(float(m.decision_function(x)[0]-m.decision_function(baseline)[0]),5)
   r['feature_effects']=effects; r['inputs']=dict(zip(['heart_rate','spo2','temperature'],v))
   if anomaly: alert('vital_anomaly','Statistical deviation from synthetic training distribution; not a diagnosis.')
  elif kind=='mobility':
   v=nums(d,FEATURES,[(0,100)]*3+[(0,10000)]*2+[(0,180),(0,10000)]); r=mobility([v])[0]; c.execute('INSERT INTO mobility_readings(patient_id,'+','.join(FEATURES)+',predicted_activity,recorded_at,source) VALUES(?,?,?,?,?,?,?,?,?,?,?)',(pid,*v,r['prediction'],t,'MANUAL_DEMO'))
  elif kind=='platform':
   z=nums(d,['zone1','zone2','zone3','zone4'],[(0,1000)]*4); v=nums(d,['pulses','ppr','circumference','voltage','current'],[(0,1e8),(0,1e6),(0,10),(0,1000),(0,1000)]); mode=d['mode']; occ=d['occupancy'];
   if mode not in ['wheelchair','bed','transfer','general'] or occ not in ['occupied','unoccupied','unknown']: raise ValueError('Invalid mode or occupancy')
   warnings=[]
   if min(z)>0 and max(z)/min(z)>=2: warnings.append('Pressure imbalance'); alert('pressure_imbalance','Demo pressure ratio >= 2')
   if 0<v[3]<10: warnings.append('Low voltage'); alert('low_voltage_demo','Demo voltage below 10 V')
   r={'prediction':', '.join(warnings) or 'No configured rule triggered','zones':z,'distance_m':v[0]/v[1]*v[2] if v[1] and v[2] else None,'mode':mode,'occupancy':occ,'voltage':v[3],'current':v[4]}; c.execute('INSERT INTO platform_state(patient_id,mode,changed_at) VALUES(?,?,?)',(pid,mode,t)); c.execute('INSERT INTO sensor_events(patient_id,sensor_type,payload_json,recorded_at,source) VALUES(?,?,?,?,?)',(pid,'platform',json.dumps(r),t,'MANUAL_DEMO'))
  else: raise ValueError('Unknown analysis')
  c.execute('INSERT INTO analysis_results(patient_id,kind,result,recorded_at) VALUES(?,?,?,?)',(pid,kind,json.dumps(r),t)); return r
def route(method,path,d):
 if path=='/api/patients':
  with connect() as c:
   if method=='POST':
    code=str(d['code']).strip()[:40]; name=str(d['name']).strip()[:100]; age=int(d['age']);
    if not code or not name or not 0<=age<=120: raise ValueError('Invalid demo patient')
    c.execute('INSERT INTO patients(patient_code,full_name,age,created_at,notes) VALUES(?,?,?,?,?)',(code,name,age,stamp(),'Demo only'))
   return [dict(x) for x in c.execute('SELECT id,patient_code,full_name,age FROM patients ORDER BY id')]
 if path=='/api/history':
  with connect() as c: return {k:[dict(x) for x in c.execute(f'SELECT * FROM {k} WHERE patient_id=? ORDER BY id DESC LIMIT 100',(int(d['patient_id']),))] for k in ['patient_vitals','mobility_readings','sensor_events','safety_alerts','analysis_results','patient_ecg_events']}
 if path.startswith('/api/analyze/') and method=='POST': return analyze(path.split('/')[-1],d)
 if path=='/api/ack' and method=='POST':
  with connect() as c:
   n=c.execute("UPDATE safety_alerts SET status='ACKNOWLEDGED',acknowledged_at=?,resolution_notes=? WHERE id=? AND patient_id=? AND status='OPEN'",(stamp(),str(d.get('note',''))[:500],int(d['id']),int(d['patient_id']))).rowcount
   if not n: raise ValueError('Open alert not found')
   c.execute('INSERT INTO audit_events(action,entity_type,entity_id,details,created_at) VALUES(?,?,?,?,?)',('alert_acknowledged','safety_alert',str(d['id']),'Local demo operator',stamp())); return {'ok':True}
 if path=='/api/csv' and method=='POST':
  rows=list(csv.DictReader(io.StringIO(d['csv']))); 
  if not 1<=len(rows)<=10000: raise ValueError('CSV must contain 1–10000 rows')
  return mobility([nums(r,FEATURES,[(0,100)]*3+[(0,10000)]*2+[(0,180),(0,10000)]) for r in rows])
 if path=='/api/ecg':
  from ml.inspect_ecg import inspect_record
  rec=str(d.get('record','100')); result=inspect_record(rec,duration_seconds=10); return {'record':rec,'signal':result['signal'].tolist(),'frequency':float(result['sampling_frequency']),'prediction':'Classifier unavailable unless trained; waveform only'}
 raise ValueError('Unknown endpoint')
class Handler(BaseHTTPRequestHandler):
 def dispatch(self, method):
  if PUBLIC_DEMO:
   with DEMO_LOCK:
    self.dispatch_request(method)
  else:
   self.dispatch_request(method)

 def dispatch_request(self, method):
  context = None
  self.demo_token = None
  try:
   if PUBLIC_DEMO:
    token, database = get_session(
     self.headers.get('Cookie')
    )
    self.demo_token = token
    context = SESSION_DB.set(database)
    init()
   self.handle_request(method)
  except ValueError as e:
   self.send_error(503, str(e))
  finally:
   if context is not None:
    SESSION_DB.reset(context)

 def end_headers(self):
  if PUBLIC_DEMO:
   if getattr(self, 'demo_token', None):
    self.send_header(
     'Set-Cookie',
     session_cookie(self.demo_token)
    )
   self.send_header('Cache-Control', 'no-store')
  super().end_headers()
 def handle_request(self,method):
  u=urlparse(self.path)
  try:
   if method=='GET' and u.path in ['/charts/'+n+'.png' for n in ('roc','pr','matrix','importance','decision','vital')]:
    b=(ROOT/'frontend'/u.path.lstrip('/')).read_bytes(); self.send_response(200); self.send_header('Content-Type','image/png'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b); return
   if u.path=='/' and method=='GET':
    b=(ROOT/'frontend/index.html').read_bytes(); self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.end_headers(); self.wfile.write(b); return
   if method=='POST':
    if self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host',''),'https://'+self.headers.get('Host','')): raise ValueError('Cross-origin request rejected')
    n=int(self.headers.get('Content-Length','0')); 
    if n<1 or n>1000000: raise ValueError('Request too large')
    d=json.loads(self.rfile.read(n))
   else: d={k:v[0] for k,v in parse_qs(u.query).items()}
   result=route(method,u.path,d); status=200
  except (ValueError,KeyError,TypeError,sqlite3.IntegrityError) as e: result={'error':str(e)}; status=400
  except Exception as e: result={'error':'Service temporarily unavailable' if PUBLIC_DEMO else str(e)}; status=503
  b=json.dumps(result,allow_nan=False).encode(); self.send_response(status); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b)
 def do_GET(self): self.dispatch("GET")
 def do_POST(self): self.dispatch("POST")

if __name__ == "__main__":
 if not PUBLIC_DEMO:
  init()
 host = os.environ.get("HOST", "127.0.0.1")
 port = int(os.environ.get("PORT", "8000"))
 print(f"WellSpan running on {host}:{port}")
 ThreadingHTTPServer((host, port), Handler).serve_forever()
