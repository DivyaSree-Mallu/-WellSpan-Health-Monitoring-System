from pathlib import Path
import joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, precision_recall_curve, auc, confusion_matrix, accuracy_score
R=Path(__file__).resolve().parents[1]; M=R/'ml/saved_model'; O=R/'frontend/charts'; O.mkdir(exist_ok=True)
b=joblib.load(M/'mobility_activity_classifier.joblib'); m=b['model']; d=pd.read_csv(R/'datasets/mpu6050_mobility_synthetic.csv'); _,x,_,y=train_test_split(d[b['features']],d.activity,test_size=.25,random_state=42,stratify=d.activity); p=m.predict_proba(x); pred=m.predict(x); print('accuracy',accuracy_score(y,pred)); assert abs(accuracy_score(y,pred)-.9844444444444445)<1e-8
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'figure.facecolor':'white'})
def save(name): plt.tight_layout(); plt.savefig(O/(name+'.png'),dpi=145,bbox_inches='tight'); plt.close()
for kind in ['roc','pr']:
 plt.figure(figsize=(7,4.3))
 for i,c in enumerate(m.classes_):
  t=(y==c).astype(int)
  if kind=='roc': a,z,_=roc_curve(t,p[:,i]); label=f'{c} (AUC {auc(a,z):.3f})'
  else: z,a,_=precision_recall_curve(t,p[:,i]); label=c
  plt.plot(a,z,label=label,lw=2)
 plt.plot([0,1],[0,1] if kind=='roc' else [.25,.25],'--',color='#e5a329',label='Chance baseline'); plt.xlabel('False positive rate' if kind=='roc' else 'Recall'); plt.ylabel('True positive rate' if kind=='roc' else 'Precision'); plt.legend(fontsize=8); save(kind)
plt.figure(figsize=(7,4.5)); cm=confusion_matrix(y,pred,labels=m.classes_); plt.imshow(cm,cmap='Blues'); plt.xticks(range(4),m.classes_,rotation=20,ha='right'); plt.yticks(range(4),m.classes_); plt.grid(False)
for i in range(4):
 for j in range(4): plt.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>225 else '#172b45')
plt.xlabel('Predicted class'); plt.ylabel('Actual class'); save('matrix')
plt.figure(figsize=(7,4.3)); ix=np.argsort(m.feature_importances_); plt.barh(np.array(b['features'])[ix],m.feature_importances_[ix],color='#367be8'); plt.xlabel('Mean decrease in impurity (not SHAP)'); save('importance')
plt.figure(figsize=(7,4.3)); conf=p.max(axis=1); ts=np.linspace(.25,1,76); coverage=[]; acc=[]
for t in ts:
 mask=conf>=t; coverage.append(mask.mean()); acc.append((pred[mask]==y.to_numpy()[mask]).mean() if mask.any() else np.nan)
plt.plot(ts,coverage,label='Coverage'); plt.plot(ts,acc,label='Accuracy among retained predictions'); plt.xlabel('Minimum model confidence'); plt.ylabel('Fraction'); plt.legend(); save('decision')
v=joblib.load(M/'vital_anomaly_detector.joblib'); s=joblib.load(M/'vital_scaler.joblib'); hr=np.arange(40,151); plt.figure(figsize=(7,4.3)); plt.plot(hr,v.decision_function(s.transform(np.column_stack([hr,np.full(len(hr),98),np.full(len(hr),36.8)]))),color='#2563eb'); plt.axhline(0,color='#e5a329',ls='--'); plt.xlabel('Heart rate (BPM), SpO₂ 98%, temperature 36.8°C'); plt.ylabel('Isolation Forest decision score'); save('vital')
