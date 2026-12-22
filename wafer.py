"""Fourteen map-only measurements and the nine-class decision rule."""
import numpy as np
import pandas as pd
from scipy.ndimage import label, uniform_filter, binary_erosion

LABELS = ['Center','Donut','Edge-Loc','Edge-Ring','Loc','Near-full','Random','Scratch','none']
FIELDS = 'rate r0 r4 share span linearity excess r2 border streak elongation hot radius hole'.split()


def hotspot(valid, fail):
    """Find the square neighborhood most above the wafer's background."""
    h,w = valid.shape
    width = max(3, 2*round(min(h,w)*.075)+1)
    def count(mask):
        return np.rint(uniform_filter(mask.astype(float), width, mode='constant')*width**2)
    p = fail.sum()/valid.sum()
    n = count(valid)
    score = (count(fail)-n*p)/np.sqrt(n*p*(1-p)+1)
    score[~valid] = -1
    i,j = np.unravel_index(score.argmax(), score.shape)
    return score[i,j], np.hypot((2*i+1)/h-1, (2*j+1)/w-1)


def neighbor_pairs(mask):
    """Count each undirected eight-neighbor link once."""
    return ((mask[1:] & mask[:-1]).sum() + (mask[:,1:] & mask[:,:-1]).sum()
            + (mask[1:,1:] & mask[:-1,:-1]).sum()
            + (mask[1:,:-1] & mask[:-1,1:]).sum())


def streak_score(fail):
    """Short straight runs with at most one gap and a penalty for width."""
    if not fail.any():
        return 0.
    a = np.pad(fail.astype(np.int8), 2)
    i,j = np.where(fail)
    i,j = i+2,j+2
    best = np.zeros(len(i))
    for u,v in [(1,0),(0,1),(1,1),(1,-1)]:
        along = sum(a[i+t*u,j+t*v] for t in (-2,-1,1,2))
        across = sum(a[i+t*v,j-t*u] for t in (-1,1))
        best = np.maximum(best, (along>=3)*(2-across)/2)
    return best.mean()


def describe(x):
    """0 outside, 1 passing die, 2 failing die. Preserve the original grid."""
    x = np.asarray(x)
    if x.ndim != 2 or not np.isin(x,[0,1,2]).all() or not x.any():
        raise ValueError('Expected a 2D 0/1/2 array with valid dies')
    valid,fail = x>0,x==2
    m,n = int(valid.sum()),int(fail.sum())
    h,w = x.shape
    y,u = np.indices(x.shape, float)
    r = np.hypot((2*u+1-w)/w,(2*y+1-h)/h)
    rings = np.minimum((5*r).astype(int),4)
    density = np.bincount(rings[fail],minlength=5)/np.maximum(
        1,np.bincount(rings[valid],minlength=5))
    components,_ = label(fail, np.ones((3,3)))
    areas = np.bincount(components.ravel())[1:]
    size = areas.max(initial=0)
    span = linearity = elongation = border = excess = 0.
    if size>=2:
        points = np.argwhere(components==1+areas.argmax())
        span = np.hypot(*np.ptp(points,axis=0))/np.sqrt(m)
        a,b = (points-points.mean(axis=0)).T
        linearity = np.hypot(a@a-b@b,2*(a@b))/(a@a+b@b)
        if size>=4:
            lo,hi = np.linalg.eigvalsh(np.cov(points.T,bias=True))
            elongation = np.sqrt(hi/(max(lo,0)+.25))
    if n>=2:
        rim = valid & ~binary_erosion(valid,iterations=max(1,round(min(h,w)*.06)))
        border = rim[components==1+areas.argmax()].mean()-rim.sum()/m
        expected = neighbor_pairs(valid)*n*(n-1)/(m*(m-1))
        excess = (neighbor_pairs(fail)-expected)/np.sqrt(1+expected)
    hot,radius = hotspot(valid,fail)
    return dict(rate=n/m,r0=density[0],r4=density[4],share=size/max(n,1),
                span=span,linearity=linearity,excess=excess,r2=density[2],
                border=border,streak=streak_score(fail),elongation=elongation,
                hot=hot,radius=radius,hole=max(density[1:4])-density[0])


def margin(p):
    return p[:,:8].max(axis=1)-p[:,8]


def decide(p,cut):
    return np.where(margin(p)>cut,p[:,:8].argmax(axis=1),8)
