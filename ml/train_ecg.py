"""Reproducible synthetic rhythm-pattern demonstration, not clinical training."""
from pathlib import Path
import json
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
FS=250
LABELS=['regular','fast_regular','slow_regular','irregular']
def generate(label,rng):
 t=np.arange(2500)/FS; y=rng.normal(0,rng.uniform(.015,.09),len(t))+rng.uniform(.01,.15)*np.sin(2*np.pi*rng.uniform(.1,.5)*t)
 rate=rng.uniform(*{'regular':(65,95),'fast_regular':(105,150),'slow_regular':(40,55),'irregular':(65,100)}[label]); beat=rng.uniform(.2,.6)
 while beat<10:
  for offset,width,amp in [(-.16,.035,.12),(-.035,.012,-.15),(0,.018,1),(.04,.014,-.25),(.25,.065,.3)]:
   y+=amp*rng.uniform(.7,1.3)*np.exp(-.5*((t-beat-offset)/width)**2)
  beat+=60/rate*rng.uniform(*((.55,1.45) if label=='irregular' else (.94,1.06)))
 return y.astype('float32')
def features(y):
 from scipy.signal import find_peaks
 y=np.asarray(y); peaks,_=find_peaks(y,distance=int(.28*FS),prominence=.45); rr=np.diff(peaks)/FS
 return [len(peaks),np.mean(rr) if len(rr) else 0,np.std(rr) if len(rr) else 0,np.median(rr) if len(rr) else 0,np.std(rr)/max(np.mean(rr),.001) if len(rr) else 0]
def main():
 dest=ROOT/'datasets/ecg_synthetic'; dest.mkdir(exist_ok=True); data={}
 for split,n,seed in [('train',1400,601),('validation',300,602),('test',300,603)]:
  rng=np.random.default_rng(seed); labels=np.repeat(LABELS,n//4); rng.shuffle(labels); signals=np.array([generate(l,rng) for l in labels]); np.savez_compressed(dest/(split+'.npz'),signals=signals,labels=labels,ids=np.array([f'{split}-{i}' for i in range(n)]),fs=FS); data[split]=(np.array([features(y) for y in signals]),labels)
 candidates=[RandomForestClassifier(n_estimators=100,max_depth=d,random_state=42,n_jobs=2).fit(*data['train']) for d in [3,6,10]]; m=max(candidates,key=lambda m:m.score(*data['validation'])); x,y=data['test']; p=m.predict(x); report={'source':'Synthetic only; no clinical validity','sampling_hz':FS,'split_sizes':{k:len(v[1]) for k,v in data.items()},'validation_accuracy':m.score(*data['validation']),'test':classification_report(y,p,output_dict=True),'labels':LABELS,'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist(),'selected_depth':m.max_depth}; joblib.dump(m,ROOT/'ml/saved_model/ecg_synthetic.joblib'); (dest/'evaluation.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__':main()
