"""Isolated probes. Never writes to the subject or its ledger."""
from branch import *
from brain10 import *
from christus_hybrid_local.inquiry09 import bits, settle, distribution
from arena import Scene
from fork import P,sha,read
from itertools import combinations
def digest(xs):
 h=hashlib.sha256()
 for a in xs:h.update(np.ascontiguousarray(a).tobytes())
 return h.hexdigest()
class Lab(Cortex):
 def params(self):
  n=self.net;e=self.eye;m=self.mem
  return digest([n.enc,n.edge,n.err,n.count,n.slow,e.protos,e.counts,e.pairs,m.keys,m.values,m.steps,m.n,m.access,self.world.weights,self.world.cov,self.coord.link,self.reg.transition])
 def prepare(self,pic,learn=True,lag=False,cut='',swap=None):
  n=self.net;off=set(self.off)|{H,L}
  if swap is not None:
   for name in ['fast','mid','long','innovation','pending']:setattr(self.reg,name,getattr(swap.reg,name).copy())
   n.z[R]=swap.net.z[R]
  now=self.now=tiles(pic);hist,err,i=self.eye.see(pic,learn);self.symbol=i
  reg=n.z[R] if cut!='retrieval' else np.zeros(D)
  recalled,self.retrieved=self.mem.recall(n.z[V]+reg+n.z[K]) if M not in off else (np.zeros(40),-1)
  inputs={V:now-self.previous+now-.5,B:np.r_[self.body,self.cost,self.effort,self.core],
    A:np.r_[self.body,self.eye.speed.ravel(),self.eye.loc.ravel(),n.z[W]],
    M:recalled,R:self.reg.project(),W:self.error,
    C:np.r_[hist,self.eye.pairs[i]/max(1,self.eye.pairs[i].sum()),self.eye.graph.ravel()[:8]],
    K:self.coord.input(self.core,self.context)}
  if not lag:n.event(inputs,off,learn=False)
  self.sender=n.z.copy()
  z=n.event(inputs,off,learn=learn)
  gates=np.resize((0 if cut=='attention' else z[R])+z[M]+z[K],40)
  self.attention=np.exp(np.clip(gates+err,-4,4));self.attention/=self.attention.mean()
  if learn:
   if M not in off:self.mem.encode(z[V]+z[R]+z[K],now,self.cycle)
   self.coord.adapt(z[W]+z[C]+z[M])
  self.context=np.r_[z[K],z[W],z[A],z[B][:4]]
  self.previous=now.copy()
 def feature(self,a):
  x=super().feature(a)
  if getattr(self,'blind',False):x[49:63]=0
  return x
def archive_pairs():
 folder=P/'runs'/read(P/'monitor.json')['run']
 rows=list(map(json.loads,(folder/'events.jsonl').read_bytes().splitlines()))
 for d,r in zip(rows[::2],rows[1::2]):
  assert d['id']==r['id'] and sha(P/d['image'])==d['sha'] and sha(P/r['after'])==r['sha']
  yield d['id'],pixels(P/d['image']),d['options'][d['choice']],pixels(P/r['after']),d['state']
def descriptors(pic,a):
 k,x,y=a;i=min(39,y//160*8+x//160)
 return np.r_[effector(a),tiles(pic)[i],fields(pic)[i].std(),pic.mean(),pic.std()]
class Rival:
 """Generate competing partitions from observed support. No hand-written queries."""
 def __init__(self,rows):
  self.ids=[r[0] for r in rows]
  self.x=np.array([descriptors(p,a) for _,p,a,_,_ in rows])
  self.y=np.array([abs(q-p).mean() for _,p,a,q,_ in rows])
  self.w={}
  self.split=None;self.limit=None
 def choose(self,b,pic,opts,retain=True):
  ix,v,preds=b.select(opts)
  # Generate single and pair splits where outcomes on both sides differ.
  scores=np.zeros(len(opts));proposals=[]
  if self.split is None and len(self.y)>=3:self.split=np.median(self.x,axis=0);self.limit=float(np.median(self.y))
  threshold=self.limit or 0.
  ys=(self.y>threshold).astype(int);pool=distribution(ys,[0,1])
  x=np.array([descriptors(pic,a) for a in opts])
  if len(ys)>=3:
   split=self.split;hx=self.x>split;cx=x>split
   active=np.where(hx.any(0)&(~hx).any(0))[0].tolist()
   for cols in [(j,) for j in active]+list(combinations(active,2)):
    for pat in np.unique(hx[:,cols],axis=0):
     hit=(hx[:,cols]==pat).all(1);where=(cx[:,cols]==pat).all(1)
     if not where.any() or hit.sum()<2 or ys[hit].mean()==ys.mean():continue
     q=distribution(ys[hit],[0,1]);key=str((cols,pat.astype(int).tolist()))
     w=self.w.get(key,.5) if retain else .5
     info=bits(w,pool,q)
     scores[where]+=info
     proposals.append(dict(key=key,indices=np.flatnonzero(where).tolist(),refs=np.flatnonzero(hit).tolist(),pool=pool,context=q,posterior=w,info=info))
  # Expected information in local changes, weighted by the existing sensory gain.
  gain=np.array([b.attention[min(39,a[2]//160*8+a[1]//160)] if a[0] else b.attention.mean() for a in opts])
  scores*=gain
  return dict(index=int(scores.argmax()),variance=ix,classic=v,scores=scores,preds=preds,threshold=threshold,proposals=proposals)
 def update(self,d,pic,opts,ix,after,uid):
  delta=float(abs(after-pic).mean());y=int(delta>d['threshold']);changes=[]
  for h in d['proposals']:
   if ix in h['indices']:
    r=settle(h,y,uid);self.w[h['key']]=r['posterior'];changes.append(dict(key=h['key'],**r))
  self.x=np.array([descriptors(pic,opts[ix])]) if not len(self.x) else np.vstack([self.x,descriptors(pic,opts[ix])]);self.y=np.append(self.y,delta);self.ids.append(uid)
  return changes
def corestep(core,b):
 core.step(pad(np.r_[b.context,b.body,b.error[:22]],69))
 b.core=np.array([x.mean() for x in np.array_split(core.h,8)])
def trial(b,pic,a,**kw):
 m=copy.deepcopy(b);h=m.params();m.prepare(pic,learn=False,**kw)
 opts=targets(pic);_,_,pred=m.select(opts)
 p=m.predict(a)[0];assert h==m.params()
 return p,pred.mean(0),m



