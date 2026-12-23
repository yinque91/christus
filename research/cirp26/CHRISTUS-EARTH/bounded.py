"""Exploratory fork after observing saturation. No task or environment label."""
from transfer import *
class Balanced(Development):
 def update(self,x):
  c=self.core;old=c.weights.copy()
  y,records=super().update(x)
  # Heterosynaptic competition. Preserve row centration relative to parent and limit afferent norm.
  starts=c.start
  size=np.diff(np.r_[starts,len(c.post)])
  W=c.weights
  shift=np.add.reduceat(W-c.initial,starts,axis=1)/size
  W-=shift[:,c.post]
  ceiling=np.sqrt(np.add.reduceat(c.initial**2,starts))
  strength=np.sqrt(np.add.reduceat(W*W,starts,axis=1))
  W*=np.minimum(1.,ceiling/np.maximum(strength,1e-12))[:,c.post]
  np.clip(W,-.35,.35,out=W)
  self.Wdelta=np.linalg.norm(W-old,axis=1)
  return y,records
def transplant(h):
 h.d.__class__=Balanced
 return h
def diag(folder):
 logs={}
 for arm in ['both','frozen','balanced']:
  h=Habitat(list(range(16)),238833,mode='both' if arm=='balanced' else arm)
  if arm=='balanced':transplant(h)
  p=folder/arm;p.mkdir();frames=[];stats=[]
  for t in range(1120):
   if t%80==0:guard()
   frames.append(h.step())
   if len(frames)==80:
    store(p/f'log-{t-79}.npz',frames)
    c=h.d.core
    stats.append(dict(t=t+1,saturation=np.mean(abs(c.h)>.95),power=h.w.e[:16].mean(),motion=np.mean(abs(h.b.last[:,:2])),rowNorm=np.sqrt(np.add.reduceat(c.weights**2,c.start,axis=1)).mean(),edits=h.d.edits.sum()))
    frames=[]
  h.save(p/'end.npz');logs[arm]=stats;print(arm,stats[-1],flush=True)
 dump(folder/'live.json',logs)
def diagnostic(k,folder):
 ids=groups(k)[:3];d=Balanced(ids);c=d.core
 bands=[]
 for j in range(5):
  with np.load(DATA/'paired'/str(k)/f'live{j}.npz') as f:bands.append(f['z'][:,:3,:52])
 log=[];swaps=[]
 for t,x in enumerate(bands[0]):
  a,ev=d.update(x);log.append(a);swaps.extend([[t,*b] for b in ev])
  if t==119:pre=c.pre.copy();early=c.weights.copy()
 test=[probe(ids,c,b) for b in bands[1:]]
 features,v,z=map(np.stack,zip(*test))
 score=[fitScore(features[:,:,i],[y[:,i] for y in bands[1:]]) for i in range(3)]
 with (folder/f'case{k}.npz').open('xb') as f:np.savez_compressed(f,features=features,voltage=v,score=score,edits=swaps,actions=log,h=c.h,c=c.c,pre=c.pre,W=c.weights,early=early,candidate=pre)
 return dict(**structural(c,pre,early),score=score,sat=np.mean(abs(c.h)>.95))
if __name__=='__main__':
 lk=lock();p=DATA/'bounded';p.mkdir()
 dump(p/'decision.json',dict(source=digest(__file__),reason='original colony hidden saturation >99%, test row centering and parent afferent norm only; reuse locked tapes; exploratory'))
 diag(p)
 results=[]
 for k in range(32):
  guard();results.append(diagnostic(k,p))
 dump(p/'paired.json',results)
