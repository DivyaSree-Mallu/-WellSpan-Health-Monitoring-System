from pathlib import Path
import numpy as np, joblib
from ml.train_ecg import generate, features, LABELS, FS
ROOT=Path(__file__).resolve().parents[1]
def synthetic(label):
 if label not in LABELS: raise ValueError('Unknown synthetic rhythm')
 y=generate(label,np.random.default_rng()); m=joblib.load(ROOT/'ml/saved_model/ecg_synthetic.joblib'); x=[features(y)]; return {'signal':y.tolist(),'frequency':FS,'prediction':str(m.predict(x)[0]),'probabilities':dict(zip(m.classes_.tolist(),m.predict_proba(x)[0].tolist())),'source':'SYNTHETIC_DEMO','scenario':label}
def recorded(rec):
 if rec not in ('100','101','102'): raise ValueError('Available recordings: 100, 101, 102')
 base=ROOT/'datasets/ecg_samples'; lines=(base/(rec+'.hea')).read_text().splitlines(); header=lines[0].split(); channel=lines[1].split(); fs=int(header[2]);
 if header[1]!='2' or channel[1]!='212': raise ValueError('Unsupported recording format')
 with (base/(rec+'.dat')).open('rb') as f: raw=np.frombuffer(f.read(fs*10*3),dtype=np.uint8).astype(np.int32).reshape(-1,3)
 a=raw[:,0]+((raw[:,1]&15)<<8); a=np.where(a>=2048,a-4096,a); y=(a-int(channel[4]))/float(channel[2]); return {'record':rec,'signal':y.tolist(),'frequency':fs,'prediction':'Recorded research waveform only — synthetic classifier not applied','source':'MIT_BIH_RESEARCH_DATASET'}
