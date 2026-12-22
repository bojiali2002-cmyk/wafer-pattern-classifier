"""Train and evaluate using disjoint lot assignments."""
from pathlib import Path
import json,sys,joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from wafer import FIELDS,LABELS,decide,margin

def fit(df,budget=.01):
    if df.lot.isna().any() or df.groupby('lot').role.nunique().max()!=1:
        raise ValueError('Every lot must belong to exactly one split')
    if set(df.role)!={'train','validation','test'} or not df.label.isin(LABELS).all():
        raise ValueError('Check role and pattern names')
    if not np.isfinite(df[FIELDS].values).all() or not 0<=budget<1:
        raise ValueError('Check features and budget')
    tr=df.role=='train'
    val=(df.role=='validation') & (df.label=='none')
    if set(df.label[tr])!=set(LABELS) or not val.any():
        raise ValueError('Need all training classes and validation none examples')
    model=RandomForestClassifier(n_estimators=60,min_samples_leaf=2,random_state=42,n_jobs=4)
    model.fit(df.loc[tr,FIELDS],df.label[tr].map(LABELS.index))
    scores=margin(model.predict_proba(df.loc[val,FIELDS]))
    cut=float(np.sort(scores)[::-1][int(len(scores)*budget)])
    return model,cut

def evaluate(df,model,cut):
    test=df[df.role=='test']
    z=decide(model.predict_proba(test[FIELDS]),cut)
    c=confusion_matrix(test.label.map(LABELS.index),z,labels=range(9))
    return pd.DataFrame(c,index=LABELS,columns=LABELS)

if __name__=='__main__':
    df=pd.read_csv(sys.argv[1],float_precision='round_trip')
    model,cut=fit(df)
    dest=Path('local/retrained')
    dest.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,dest/'forest.joblib',compress=3)
    (dest/'threshold.json').write_text(json.dumps({'cut':cut}))
    cm=evaluate(df,model,cut)
    cm.to_csv(dest/'forest.csv')
    print(cm.to_string())
