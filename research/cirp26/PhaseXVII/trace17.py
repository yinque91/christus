"""Exploratory readout. Train on 31 pairs at 1536; hold out both histories of one entire world."""
from life import *
def trace():
 c=Development([0]).core;post=c.post*200;orig=set(post+c.pre0)
 ident={};top={};evo=[];drift=[];ret=np.zeros((2,2),int)
 for k in range(32):
  W=[];E=[]
  for s in [-1,1]:
   v=[];ee=[];states=[]
   for t in (384,768,1152,1536,1920):
    p=folder(k,s)
    with np.load(p/f'state{t}.npz') as z:
     w=z['core.weights'];e=z['core.pre'];v.append(w-c.initial);ee.append(e)
     assert np.all(z['core.steps']==heritage()['T'][groups(k)[:3]]+t)
    with np.load(p/f'log{t}.npz') as f:
     assert np.array_equal(f['t'],np.arange(t-383,t+1))
     assert np.max(abs(f['ledger'][:,-2:]))<1e-7
     for label in ('h','z','body','a','cost','plastic'):assert np.isfinite(f[label]).all()
     states.append([f['body'][:,:3,4].mean(),np.linalg.norm(f['a'][:,:,:2],axis=-1).mean(),np.mean(abs(f['h'])>.95),np.mean(f['plastic']),np.max(abs(f['ledger'][:,-2:]))])
   W.append(v);E.append(ee);evo.append(states)
   for i in range(3):
    a,b,d=[set(post+ee[j][i])-orig for j in [0,3,4]]
    ret[0]+=[len(a&d),len(a)];ret[1]+=[len(b&d),len(b)]
  W=np.array(W);E=np.array(E)
  drift.append(np.stack([np.linalg.norm(W[1]-W[0],axis=-1).mean(1),(E[1]!=E[0]).sum(2).mean(1)]))
  for t in [0,3,4]:
   ident.setdefault(t,[]).append((W[1,t]-W[0,t]).mean(0))
   # Edge incidence in directed adjacency space, independent of slot ordering
   top.setdefault(t,[]).append(np.diff([np.bincount((post+e).ravel(),minlength=40000) for e in E[:,t]],axis=0)[0]/3)
 def decode(r):
  train=np.array(r[3]);other=(train.sum(0)-train)/31
  out={}
  for i,t in [(0,384),(3,1536),(4,1920)]:
   a=np.array(r[i]);val=np.sum(a*other,axis=1)
   out[str(t)]=dict(margin=val,positive=int(sum(val>1e-12)),negative=int(sum(val< -1e-12)),tie=int(sum(abs(val)<=1e-12)))
  return out
 return dict(weight=decode(ident),edge=decode(top),retention=ret,drift=np.mean(drift,axis=0),activity=np.mean(evo,axis=0),maximum=float(np.max(np.array(evo)[:,:,4])),raw=evo)
if __name__=='__main__':
 r=trace();p=P/'trace.json'
 if not p.exists():dump(p,r)
 else:assert read(p)==json.loads(json.dumps(r,default=lambda x:x.tolist()))
 for k in ['weight','edge']:print(k,[(t,b['positive'],b['negative'],b['tie']) for t,b in r[k].items()])
 print(r['retention'],r['drift'],r['activity'])
