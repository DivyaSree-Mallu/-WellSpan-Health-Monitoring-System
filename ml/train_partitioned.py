"""Train on train.csv, select on validation.csv, evaluate once on test.csv."""
from pathlib import Path
import json, joblib, pandas as pd, sklearn
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from ml.train_mobility_model import FEATURES, CLASSES
from ml.train_vitals_model import FEATURES as VF
R=Path(__file__).resolve().parents[1]; M=R/'ml/saved_model'
def load(kind): return [pd.read_csv(R/'datasets'/kind/(s+'.csv')) for s in ('train','validation','test')]
def metrics(y,p,labels): return dict(accuracy=accuracy_score(y,p),classification_report=classification_report(y,p,labels=labels,output_dict=True,zero_division=0),confusion_matrix=confusion_matrix(y,p,labels=labels).tolist())
def main():
 a,b,c=load('mobility'); candidates=[]
 for depth in (8,16,None):
  m=RandomForestClassifier(n_estimators=150,max_depth=depth,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=2).fit(a[FEATURES],a.activity)
  candidates.append((f1_score(b.activity,m.predict(b[FEATURES]),average='macro'),depth,m))
 score,depth,m=max(candidates,key=lambda x:x[0]); report=metrics(c.activity,m.predict(c[FEATURES]),CLASSES)|dict(model='RandomForestClassifier',features=FEATURES,classes=CLASSES,train_samples=len(a),validation_samples=len(b),test_samples=len(c),validation_macro_f1=score,selected_max_depth=depth,validation_candidates=[{'max_depth':d,'macro_f1':s} for s,d,_ in candidates],data_origin='SYNTHETIC_DEMO_ONLY',sklearn_version=sklearn.__version__)
 joblib.dump(dict(model=m,features=FEATURES,classes=CLASSES,data_origin='SYNTHETIC_DEMO_ONLY'),M/'mobility_activity_classifier.joblib'); (M/'mobility_training_report.json').write_text(json.dumps(report,indent=2)); print('Mobility test accuracy',report['accuracy'])
 a,b,c=load('vitals'); scaler=StandardScaler().fit(a[VF].to_numpy()); x=scaler.transform(a[VF].to_numpy()); v=scaler.transform(b[VF].to_numpy()); t=scaler.transform(c[VF].to_numpy()); y=(b.scenario!='baseline').astype(int); z=(c.scenario!='baseline').astype(int); candidates=[]
 for contamination in (.01,.02,.04,.08):
  m=IsolationForest(n_estimators=150,contamination=contamination,random_state=42,n_jobs=2).fit(x); candidates.append((f1_score(y,(m.predict(v)==-1).astype(int)),contamination,m))
 score,k,m=max(candidates,key=lambda x:x[0]); report=metrics(z,(m.predict(t)==-1).astype(int),[0,1])|dict(model='IsolationForest',features=VF,train_samples=len(a),validation_samples=len(b),test_samples=len(c),validation_anomaly_f1=score,contamination_parameter=k,validation_candidates=[{'contamination':d,'anomaly_f1':s} for s,d,_ in candidates],data_origin='SYNTHETIC_DEMO_ONLY',warning='Injected high heart rate only; not clinical validation.',sklearn_version=sklearn.__version__)
 joblib.dump(m,M/'vital_anomaly_detector.joblib'); joblib.dump(scaler,M/'vital_scaler.joblib'); (M/'vital_training_report.json').write_text(json.dumps(report,indent=2)); print('Vital test accuracy',report['accuracy'])
if __name__=='__main__': main()
