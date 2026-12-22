"""Synthetic maps for learning only. No production data."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from wafer import describe,LABELS

def example(name='Center',seed=0):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[-18:19,-18:19]/18
    r=np.hypot(x,y)
    u,v=rng.uniform(-.06,.06,2)
    shapes={'Center':r<.28,'Donut':abs(r-.51)<.09,
            'Edge-Loc':np.hypot(x-.82-u,y-v)<.23,'Edge-Ring':r>.84,
            'Loc':np.hypot(x-.43-u,y-.27-v)<.2,'Near-full':r<=1,
            'Random':r<=1,'Scratch':(abs(y-.55*x-u)<.04)&(abs(x)<.7),
            'none':r<0}
    prob={'Random':.32,'Near-full':.94}.get(name,.86)
    fail=rng.random(r.shape)<np.where(shapes[name],prob,.045)
    return np.where(r<=1,1+fail,0).astype('uint8')

def show(ax,x,title):
    ax.imshow(x,cmap=ListedColormap(['#f7f9fb','#294861','#ffae40']),
              vmin=0,vmax=2,interpolation='nearest')
    ax.set_title(title,fontsize=10)
    ax.axis('off')

def practice():
    rows=[]
    for lot in range(12):
        role='train' if lot<8 else 'validation' if lot<10 else 'test'
        for name in LABELS:
            rows.append(dict(lot=lot,role=role,label=name,**describe(example(name,lot))))
    return pd.DataFrame(rows)

if __name__=='__main__':
    Path('local').mkdir(exist_ok=True)
    np.save('local/example.npy',example())
