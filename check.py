"""Smoke test, plus optional full historical regression check."""
from pathlib import Path
import numpy as np
import pandas as pd
from demo import example,practice
from company import to_map
from predict import predict,load
from train import fit,evaluate
from wafer import describe,LABELS,FIELDS,decide

assert predict(example())['pattern'] in LABELS
assert describe(np.ones((5,5)))['rate']==0
assert describe(np.full((5,5),2))['rate']==1
assert set(describe(example()))==set(FIELDS)
for x in [np.zeros((3,3)),np.array([[1,3]]),np.ones(4)]:
    try:
        describe(x)
    except ValueError:
        continue
    raise AssertionError('Invalid map accepted')
df=practice()
fit(df)
df.loc[0,'role']='test'
try:
    fit(df)
except ValueError:
    pass
else:
    raise AssertionError('Lot overlap accepted')
print('Smoke checks passed')
if Path('local/maps.csv').exists():
    df=pd.read_csv('local/maps.csv',float_precision='round_trip')
    cm=evaluate(df,*load())
    assert np.array_equal(cm.values,pd.read_csv('results/forest.csv',index_col=0).values)
    print('Historical matrix reproduced')
