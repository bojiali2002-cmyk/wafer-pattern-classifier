"""Optional WM-811K extraction. Only open a trusted original archive."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from loader import load_wm811k
from wafer import describe, LABELS

def scalar(x):
    return np.asarray(x).item() if np.size(x) else None

if __name__=='__main__':
    data=load_wm811k(sys.argv[1])
    split=pd.read_csv('results/lot_split.csv').set_index('lotName').dataset_split.to_dict()
    rows=[]
    for i,r in enumerate(data.itertuples()):
        name=scalar(r.failureType)
        if name is None:
            continue
        official=scalar(r.trianTestLabel)
        assert official in ('Training','Test') and name in LABELS
        role='test' if official=='Test' else split.get(r.lotName,'train')
        if role!='exclude':
            rows.append(dict(lot=r.lotName,role=role,label=name,**describe(r.waferMap)))
    df=pd.DataFrame(rows)
    assert df.role.value_counts().to_dict()=={'train':43292,'validation':10869,'test':118595}
    Path('local').mkdir(exist_ok=True)
    df.to_csv('local/maps.csv',index=False)
