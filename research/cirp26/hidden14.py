"""Run only after the complete training stage. No return path to session."""
from inherit14 import *
def exam(d,s):
 rows=[]
 for j,(src,pair,frames) in enumerate(scenes(s,16,True)):
  if j>=8:
   pair=pair[:,:,::-1].copy();frames=frames[:,:,::-1].copy()
  cell=encode_scene(d,(src,pair,frames));_,u,v,_,p=cell
  y=np.stack([sight(f)[:2]-p for f in frames])
  l=risk(v,y).mean(1)
  rows.append([u,l,v,y])
 return rows
def score(rows,W):
 u=np.stack([v[0] for v in rows]);l=np.stack([v[1] for v in rows])
 f=np.einsum('ab,tbc->tac',u,W)
 risk=l[np.arange(len(l)),f.argmin(2)]
 return risk.mean(1),risk[:,8:].mean(1),((f-l)**2).mean((1,2))

