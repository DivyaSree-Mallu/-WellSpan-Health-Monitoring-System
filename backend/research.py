"""Local recorded-data research endpoints; never writes patient records."""
from pathlib import Path
import json, os
from functools import lru_cache
ROOT=Path.home()/'Downloads'
LOCAL_DATA=Path(os.environ.get("WELLSPAN_DATA_DIR", str(ROOT/'WellSpan_Real_Datasets'))) 
DATA=Path(__file__).resolve().parents[1]/"research_assets"/"datasets" if os.getenv("PUBLIC_DEMO")=="1" or not LOCAL_DATA.exists() else LOCAL_DATA
@lru_cache(maxsize=8)
def folder(prefix, report):
    matches=sorted(p for p in ROOT.glob(prefix+'*') if (p/report).is_file())
    if not matches: raise ValueError('Missing research folder: '+prefix)
    return matches[-1]
def report(prefix,name):
    return json.loads((Path(__file__).resolve().parents[1]/"research_assets"/"reports"/name).read_text(encoding='utf-8'))
@lru_cache(maxsize=4)
def model(prefix,report_name,name):
    import joblib
    return joblib.load(Path(__file__).resolve().parents[1]/"research_assets"/"models"/name)
def index(d,n):
    i=int(d.get('index',0))
    if not 0<=i<n: raise ValueError('Index outside recorded data')
    return i
def route(path,d):
    import numpy as np
    if path=='/api/research/reports':
        return {'baseline':report('WellSpan_4_Research_','training_report.json'),'optimized':report('WellSpan_4_1_Research_','optimization_report.json'),'cardiac':report('WellSpan_4_2_Research_','cardiac_report.json')}
    if path=='/api/research/vitals':
        import pandas as pd
        files=sorted(DATA.rglob('*_Numerics.csv')); f=files[index({'index':d.get('record',0)},len(files))]; df=pd.read_csv(f);df.columns=df.columns.str.strip();i=index(d,len(df)); cols=['HR','PULSE','RESP','SpO2']; x=df.loc[i,cols].to_numpy(dtype=float)
        if not np.isfinite(x).all() or min(x)<=0 or x[-1]>100: raise ValueError('Missing or invalid recorded reading; choose another index')
        m=model('WellSpan_4_Research_','training_report.json','vitals.joblib')['model'];return dict(source='BIDMC recorded research',record=f.stem,index=i,total=len(df),readings=dict(zip(cols,x.tolist())),temperature=None,anomaly=bool(m.predict([x])[0]==-1),score=float(m.decision_function([x])[0]))
    if path=='/api/research/mobility':
        base=next(DATA.rglob('X_test.txt')).parent
        x=np.loadtxt(base/'X_test.txt');y=np.loadtxt(base/'y_test.txt',dtype=int);i=index(d,len(x));m=model('WellSpan_4_Research_','training_report.json','mobility.joblib')['model'];names=['Walking','Upstairs','Downstairs','Sitting','Standing','Lying'];return dict(source='UCI HAR recorded feature window',index=i,total=len(x),prediction=names[int(m.predict(x[i:i+1])[0])-1],reference=names[y[i]-1],features=561)
    if path=='/api/research/ecg':
        import wfdb
        from backend.research_cardiac import extract,predict
        r=str(d.get('record','100'))
        if r not in ['100','109','208','210','215','221','223','231']: raise ValueError('Unsupported record')
        base=next(DATA.rglob('100.hea')).parent; rec=wfdb.rdrecord(str(base/r)); fs=rec.fs
        if fs!=360 or 'MLII' not in rec.sig_name: raise ValueError('Unsupported lead or sample rate')
        sig=rec.p_signal[:,rec.sig_name.index('MLII')]; start=index(d,len(sig)//3600)*3600; end=min(start+3600,len(sig)); a=max(0,start-7200);b=min(len(sig),end+360);x,loc,peaks=extract(sig[a:b],fs);m=model('WellSpan_4_2_Research_','cardiac_report.json','ecg_hierarchical.joblib'); pred=predict((m['gate'],m['sub']),x,m['threshold']) if len(x) else [];return dict(source='MIT-BIH recorded waveform; experimental batch inference',record=r,index=start//3600,total=len(sig)//3600,fs=fs,signal=sig[start:end:3].tolist(),markers=[dict(sample=int(p+a-start),label=str(v)) for p,v in zip(loc,pred) if start<=p+a<end],detected=[int(p+a-start) for p in peaks if start<=p+a<end])
    raise ValueError('Unknown research endpoint')
