"""Prepare reproducible disjoint data partitions; existing deployed models are unchanged."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1]/'datasets'
def main():
    d=pd.read_csv(ROOT/'mpu6050_mobility_synthetic.csv'); d.insert(0,'sample_id',range(len(d)))
    train,rest=train_test_split(d,test_size=.30,stratify=d.activity,random_state=42)
    val,test=train_test_split(rest,test_size=.5,stratify=rest.activity,random_state=42)
    manifest={}
    for name,part in zip(('train','validation','test'),(train,val,test)):
        folder=ROOT/'mobility'; folder.mkdir(exist_ok=True); part.to_csv(folder/f'{name}.csv',index=False)
    manifest['mobility']={n:len(p) for n,p in zip(('train','validation','test'),(train,val,test))}
    folder=ROOT/'vitals'; folder.mkdir(exist_ok=True)
    for name,n,seed in [('train',5600,142),('validation',1200,143),('test',1200,144)]:
        rng=np.random.default_rng(seed); x=np.column_stack([np.clip(rng.normal(78,9,n),52,110),np.clip(rng.normal(97.8,.8,n),95,100),np.clip(rng.normal(36.8,.25,n),36,37.5)])
        d=pd.DataFrame(x,columns=['heartRate_BPM','spo2_percent','temperature_C']); d['scenario']='baseline'; d['data_origin']='SYNTHETIC_DEMO'; d.insert(0,'sample_id',[f'{name}-{i}' for i in range(n)])
        if name!='train':
            idx=rng.choice(n,n//5,replace=False); d.loc[idx,'heartRate_BPM']=rng.uniform(120,150,len(idx)); d.loc[idx,'scenario']='injected_anomaly'
        d.to_csv(folder/f'{name}.csv',index=False)
    manifest['vitals']={'train':5600,'validation':1200,'test':1200,'note':'independent synthetic generation; validation/test include injected anomalies'}
    manifest['ecg']={'status':'provisional record-level partition, insufficient for credible evaluation','train':['100'],'validation':['101'],'test':['102']}
    folder=ROOT/'ecg'; folder.mkdir(exist_ok=True)
    for name in ('train','validation','test'):
        (folder/f'{name}.txt').write_text('\n'.join(manifest['ecg'][name])+'\n')
    (ROOT/'split_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__': main()
