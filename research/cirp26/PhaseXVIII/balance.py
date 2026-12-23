"""Exploratory paired univariate distribution matching, offline only."""
from score import *
def pair(x,seed):
 # x [law,time,body,channel]. Random simultaneous tie breaker, no dependence on law.
 tie=np.random.default_rng(seed).uniform(size=x.shape[1:])
 ix=np.lexsort((np.broadcast_to(tie,x.shape),x),axis=1)
 z=np.take_along_axis(x,ix,axis=1)
 ref=z.mean(axis=0,keepdims=True)
 y=np.empty_like(x)
 np.put_along_axis(y,ix,np.broadcast_to(ref,x.shape),axis=1)
 assert np.array_equal(*np.sort(y,axis=1))
 return y
def control(k,r):
 safe();d=loc(k,r);p=d/'equal.npz'
 if p.exists():return
 with np.load(d/'bank.npz') as z:X=z['X']
 src=ancestor(k,r)
 rows=[]
 for b in S:
  obj=[copy.deepcopy(src.d) for _ in S];timepoints=[]
  for t in T:
   xs=[]
   for l in S:
    with np.load(d/f'{label(l,b)}_{t}_log.npz') as z:xs.append(z['z'][:,:,:52])
   y=pair(np.stack(xs),[251857,k,t,int(r>0),int(b>0)])
   out=[]
   for h,x in zip(obj,y):
    for row in x:h.update(row)
    out.append(feature(src,X,(h.core.weights,h.core.pre)))
   timepoints.append(out)
  rows.append(timepoints)
 npz(p,F=np.asarray(rows).transpose(1,2,0,3,4,5))
 print(k,r,flush=True)
if __name__=='__main__':
 a=sys.argv[1];plan=P/'balance_plan.json'
 if a=='seal':
  dump(plan,dict(code=digest(__file__),time=time.time(),design='Post hoc after formal results, paired exact sensor marginal matching per individual, phase and skin, same encoder and readout; no rerun of live simulation. Order and higher statistics not matched.'))
 elif a=='report':
  rows=[]
  for k in range(32):
   for r in S:
    with np.load(loc(k,r)/'equal.npz') as z:rows.append(z['F'])
  f=np.asarray(rows).reshape(32,2,2,2,2,3,3,200)
  with np.load(D/'readout.npz') as z:y=z['Y']
  record('balance.json',{str(t):decode(f[:,:,i],y) for i,t in enumerate(T)})
 else:
  assert digest(__file__)==read(plan)['code'];i=int(a);assert i in (0,1)
  lk=mutex('balance'+a)
  for k in range(i,32,2):
   for r in S:control(k,r)
