"""Frozen endpoints, lower position errors are better."""
import numpy as np
from math import comb
def metrics(p,free,effect,other):
 # Screen-space units. Hold is a forecast of no change, for every action.
 d=p[1:]-p[:1];truth=effect[1:];outcome=free+effect
 err=np.linalg.norm(p-outcome,axis=1);mag=np.linalg.norm(outcome,axis=1)
 moving=mag>0
 actual=np.linalg.norm(truth,axis=1)>np.linalg.norm(free)
 inferred=np.linalg.norm(d,axis=1)>np.linalg.norm(p[0])
 return dict(effect2=float(((d-truth)**2).sum(axis=1).mean()),
  displacement=float(err.mean()),moving=float(err[moving].mean()),free=float(err[0]),
  direction=float(((d*truth).sum(1)>0).mean()),
  attribution=float((actual==inferred).mean()),own=float(actual.mean()),
  interference=float(np.linalg.norm((other[1:]-other[:1])-d,axis=1).mean()))
def aggregate(a):
 r={k:np.mean([x[k] for x in a]).item() for k in a[0]};r['rmse']=r['effect2']**.5
 return r
def sign(a,b):
 d=np.array(a)-b;n=int(np.count_nonzero(d));w=int((d<0).sum())
 p=min(1.,2*sum(comb(n,i) for i in range(max(w,n-w),n+1))/2**n)
 return dict(wins=w,n=n,p=p,delta=float(d.mean()),pass_test=bool(p<=.05/8 and d.mean()<0 and w>n/2))

