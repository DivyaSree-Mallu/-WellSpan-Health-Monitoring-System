"""Offline detected-beat research; does not modify WellSpan or provide clinical alerts."""
from pathlib import Path
import json, datetime
import numpy as np
from scipy.signal import butter, sosfilt, find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import joblib
ROOT=Path.home()/'Downloads'/'WellSpan_Real_Datasets'
LABELS=['N','S','V','F']
MAP={c:k for k,chars in [('N','NLRej'),('S','AaJS'),('V','VE'),('F','F')] for c in chars}

def extract(signal,fs):
    # Causal filter; peak detection is batch, not a streaming implementation.
    z=sosfilt(butter(3,[5,25],fs=fs,btype='bandpass',output='sos'),signal)
    peaks,_=find_peaks(np.abs(z),distance=int(.25*fs),prominence=max(.03,3*np.median(np.abs(z))))
    x=[]; loc=[]
    for i,p in enumerate(peaks):
        if i<4 or p<90 or p+126>len(z):continue
        w=z[p-90:p+126]; rr=np.diff(peaks[i-4:i+1])/fs
        q=w[65:115]; amp=np.max(np.abs(q))
        x.append(np.r_[w[::3],rr,rr[-1]/max(np.median(rr[:-1]),.001),np.ptp(q),np.sum(np.abs(q)>=amp*.5)/fs,np.mean(q*q),np.std(w)])
        loc.append(p)
    return np.asarray(x).reshape(-1,81),np.asarray(loc,dtype=int),peaks

def match(peaks,truth,tolerance):
    pairs=[]; i=j=0
    while i<len(peaks) and j<len(truth):
        delta=peaks[i]-truth[j]
        if delta < -tolerance:i+=1
        elif delta > tolerance:j+=1
        else:pairs.append((i,j));i+=1;j+=1
    return pairs

def fit(x,y):
    gate=HistGradientBoostingClassifier(max_iter=100,random_state=42)
    b=(y!='N').astype(int);gate.fit(x,b,sample_weight=compute_sample_weight('balanced',b))
    a=y!='N'; sub=HistGradientBoostingClassifier(max_iter=100,random_state=42)
    sub.fit(x[a],y[a],sample_weight=compute_sample_weight('balanced',y[a]))
    return gate,sub

def predict(models,x,threshold=.65):
    gate,sub=models; p=gate.predict_proba(x); q=sub.predict_proba(x)
    probs=np.column_stack([p[:,0],p[:,1,None]*q]); labels=np.concatenate((['N'],sub.classes_))
    ix=probs.argmax(axis=1); pred=labels[ix].astype('<U12'); pred[probs.max(axis=1)<threshold]='uncertain';return pred

