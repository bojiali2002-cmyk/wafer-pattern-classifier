"""Offline single-wafer inference."""
import argparse,json,joblib
from pathlib import Path
import numpy as np
import pandas as pd
from wafer import describe,decide,margin,FIELDS,LABELS

ROOT=Path(__file__).resolve().parent

def load(folder=ROOT/'models'):
    model=joblib.load(folder/'forest.joblib')
    model.n_jobs=1
    assert list(model.feature_names_in_)==FIELDS and list(model.classes_)==list(range(9))
    return model,json.loads((folder/'threshold.json').read_text())['cut']

def predict(x,folder=ROOT/'models'):
    model,cut=load(folder)
    p=model.predict_proba(pd.DataFrame([describe(x)])[FIELDS])
    return {'pattern':LABELS[decide(p,cut)[0]],'margin':float(margin(p)[0]),'threshold':cut}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('--model',type=Path,default=ROOT/'models')
    args=parser.parse_args()
    print(predict(np.load(args.path,allow_pickle=False),args.model))
