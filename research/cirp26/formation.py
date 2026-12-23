"""Candidate generation on numeric experience only. No evaluator or task reward."""
from mechanisms import Lab, corestep, digest, unit, np, copy, R, K, M, V, effector, tiles

def sight(frame):
 # Contrast-weighted figure moments. No colour names, object masks or physics input.
 x=frame.astype(float);z=abs(x-np.median(x));w=np.maximum(z-z.std(),0)
 w/=max(1e-12,w.sum())
 u=w.sum(0)@np.arange(x.shape[1]);v=w.sum(1)@np.arange(x.shape[0])
 return np.array([u,v,(w*x).sum(),x.mean(),x.std(),np.sum(w*w),np.sum(w*(np.arange(x.shape[1])-u)**2),np.sum(w*(np.arange(x.shape[0])[:,None]-v)**2)])
def extract(pair,b):
 old=sight(pair[0]);x=sight(pair[1]);motion=x[:2]-old[:2]
 return np.r_[x,motion,b.core,b.net.z[K],b.net.z[R],b.net.z[V][:4]],motion
def menu(x):
 return [[0,0,0]]+[[i,int(round(x[0]*1280/96)),int(round(x[1]*800/60))] for i in range(1,5)]
def partition(x):
 # Two centroid fit per nonconstant coordinate from previously seen data.
 lo=x.min(0);hi=x.max(0)
 for _ in range(4):
  on=x>(lo+hi)/2
  lo=(x*~on).sum(0)/np.maximum(1,(~on).sum(0))
  hi=np.where(on.any(0),(x*on).sum(0)/np.maximum(1,on.sum(0)),lo)
 return (hi+lo)/2,(hi-lo)>1e-8
class Induction:
 def __init__(self):
  self.x=[];self.y=[];self.ids=[];self.act=[];self.drift=[];self.cut=None;self.active=None;self.loss=None
 def encode(self,x,v,a,y,uid):
  self.x.append(x);self.drift.append(v);self.act.append(a);self.y.append(y);self.ids.append(uid)
  if len(self.x)==10:
   self.cut,self.active=partition(np.stack(self.x))
   self.loss=np.zeros((2,len(x)+1))
 def infer(self,x,v,blind=False,trim=False,shuffle=False,reset=False):
  n=len(self.y);d=len(x)+1
  # Competing generators: outcome itself or deviation from measured prior displacement.
  # Candidate contexts are generated independently of the supplied action IDs.
  gate=np.zeros(d,bool);gate[0]=True
  hit=np.ones((d,n),bool)
  if self.cut is not None:
   gate[1:]=self.active
   hit[1:]=((np.asarray(self.x)>self.cut)==(x>self.cut)).T
  if trim:hit[:,:max(0,n-8)]=False
  actions=np.asarray(self.act,dtype=int)
  labels=(np.arange(5)[:,None]==actions)
  if blind:labels[:]=True
  links=hit[:,None,:]&labels[None,:,:]
  counts=links.sum(-1);f=links.astype(float)
  target=np.asarray(self.y).reshape(n,2)
  if shuffle and n:target=np.roll(target,1,axis=0)
  last=np.asarray(self.drift).reshape(n,2)
  u=np.stack([target,target-last])
  totals=np.einsum('dan,bnc->bdac',f,u)
  mean=totals/np.maximum(1,counts)[None,:,:,None]
  # Empty local cells borrow the unconditional prediction.
  mean=np.where((counts==0)[None,:,:,None],mean[:,:1],mean)
  mean[1]+=v
  losses=np.zeros((2,d)) if self.loss is None or reset else self.loss
  weight=np.exp(-np.minimum(700,(losses-losses[:,gate].min())/2))
  weight[:,~gate]=0;weight/=weight.sum()
  pred=np.einsum('bd,bdac->ac',weight,mean)
  spread=(((mean-pred)**2).sum(-1)*weight[:,:,None]).sum((0,1))
  novelty=(weight.sum(0)[:,None]/(1+counts)).sum(0)
  # Variance in units of past outcome energy. No desired action, sign or state.
  power=float(np.mean(np.sum(target**2,axis=1))) if n else 0.
  score=spread+power*novelty
  return dict(mean=mean,pred=pred,weight=weight,score=score,spread=spread,counts=counts,hit=hit,gate=gate)
 def revise(self,h,index,y):
  errors=((h['mean'][:,:,index]-y)**2).sum(-1)
  # Heavy-tailed predictive evidence; large misses remain in the archive.
  if self.loss is not None:self.loss+=np.log1p(errors/2)
  return errors
class Probe:
 def __init__(self,b,c,arm):
  self.b=copy.deepcopy(b);self.c=copy.deepcopy(c);self.arm=arm;self.bank=Induction()
  if arm=='E':self.b.off=(M,)
  self.b.blind=arm=='B'
 def observe(self,pair,testing=False):
  b=copy.deepcopy(self.b) if testing else self.b
  h=b.params()
  b.prepare(pair[1]/255.,learn=not testing and self.arm!='D')
  if testing or self.arm=='D':assert h==b.params()
  x,v=extract(pair,b);opts=menu(x)
  model=self.bank.infer(x,v,blind=self.arm=='B',trim=self.arm=='E',shuffle=self.arm=='F')
  # Precision/disagreement is the design signal in this numerical branch.
  # Attentional gain from the inherited cortex and its forecast variance break ties.
  _,support,_=b.select(opts)
  val=model['score'];winner=int(np.lexsort((support,val))[-1])
  return b,x,v,opts,model,winner,support
 def accept(self,obs,chosen,frame,uid):
  b,x,v,opts,h,_,_=obs;arm=self.arm
  y=sight(frame)[:2]-x[:2]
  observed=0 if arm=='B' else (chosen+1)%5 if arm=='G' else chosen
  if arm=='G':observed=(chosen+1+len(self.bank.ids)%4)%5
  r=copy.deepcopy(self.bank) if arm=='D' else self.bank
  errors=r.revise(h,observed,y)
  r.encode(x,v,observed,y,uid)
  a=opts[observed]
  u=copy.deepcopy(b) if arm=='D' else b
  u.learn(a,frame/255.,1.,float(np.linalg.norm(y)))
  if arm=='D':
   for k in ('pred','error','cycle','body','cost','effort'):setattr(b,k,getattr(u,k))
  if arm=='B':b.body*=0
  corestep(self.c,b)
  return y,errors,observed

