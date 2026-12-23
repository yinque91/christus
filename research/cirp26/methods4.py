"""Bounded symbolic induction. No interpreter, file access, labels or evaluation scene import."""
import numpy as np
from inquiry3 import sense
from formation import sight
from cirp import M,R,K
# A tree stores only integer operand IDs and generic binary operations.
def length(x):return 0 if isinstance(x,int) else 1+length(x[1])+length(x[2])
def key(x):return str(x)
def evaluate(tree,data,cache):
 if tree not in cache:
  if isinstance(tree,int):z=data[:,tree]
  else:
   op,l,r=tree;a=evaluate(l,data,cache);b=evaluate(r,data,cache)
   if op==0:z=a+b
   elif op==1:z=a-b
   elif op==2:z=(a+b)/2
   elif op==3:z=np.maximum(a,b)
   elif op==4:z=np.minimum(a,b)
   else:raise ValueError(op)
  cache[tree]=z
 return cache[tree]
def outputs(trees,x):
 cache={}
 return np.stack([evaluate(t,x,cache) for t in trees],axis=1)
def senses(preview,s,b,cut=''):
 frames,source,motor,phase=preview
 x=sense(frames);u=sense(source)
 # Retain pixel resolution in actuator displacement estimates.
 pred=s.view(x)[-1];own=np.rint(pred[np.arange(len(motor)),motor]-pred[:,0])
 origin=np.array([48.,30.])
 c=x[:,:2]-origin;d=u[:,:2]-origin
 state=[b.core,b.net.z[M],b.net.z[R],b.net.z[K]]
 joint=[np.tile(np.zeros(2) if cut==name else val[:2],(len(x),1)) for name,val in zip(('core','M','R','K'),state)]
 return np.round(np.stack([own,c-x[:,8:],c,d-u[:,8:],d,np.c_[phase,phase],*joint],axis=1),6),x
def err(y,pred):return np.sum((y[:,None]-pred)**2,axis=2)
def score(trees,x,y,cache):
 m=np.stack([evaluate(t,x,cache) for t in trees],axis=1)
 # Robust predictive description cost with a small structural complexity term.
 return np.log1p(err(y,m)/2)+np.array([length(v) for v in trees])[None,:]*np.log(1+len(x))/len(x)
def synthesize(x,y,old,rng,randomize):
 # No domain-specific tree in the initial library. Only leaf readouts.
 leaves=list(range(x.shape[1]));pool=list(dict.fromkeys(leaves+old));cache={}
 archive=[];front=leaves
 for depth in range(3):
  left=front
  # All primitives have the same generic composition rights.
  right=leaves+([] if depth<2 else front)
  proposed=list(dict.fromkeys((op,a,b) for a in left for b in right for op in range(5)
      if a!=b and length(a)+length(b)<=2 and (op==1 or key(a)<key(b) or b not in left)))
  # Canonicalise exact duplicates on discovery data, but do not identify them by a name.
  values=score(proposed,x,y,cache)
  distinct={};rank=values.mean(0)
  for i in np.argsort(rank,kind='stable'):
   fingerprint=cache[proposed[i]].round(4).tobytes()
   if fingerprint not in distinct:distinct[fingerprint]=int(i)
  ix=np.array(list(distinct.values()))
  # Cover both frequently explained episodes and residuals of competing accounts.
  ordered=[];uncovered=np.full(len(x),np.inf)
  for _ in range(min(12,len(ix))):
   gain=np.minimum(uncovered[:,None],values[:,ix]).mean(0)
   best=int(np.argmin(gain+.03*rank[ix]));idx=ix[best]
   ordered.append(int(idx));uncovered=np.minimum(uncovered,values[:,idx]);ix=np.delete(ix,best)
  if randomize:ordered=rng.choice(list(distinct.values()),len(ordered),replace=False).tolist()
  front=[proposed[i] for i in ordered]
  archive.append(dict(terms=proposed,mean=rank.tolist(),kept=ordered))
  pool.extend(front)
 return list(dict.fromkeys(pool)),archive

def choose(pool,x,y):
 loss=score(pool,x,y,{})
 # Incremental mixture coding; the validation stream is never used to generate trees.
 ll=np.exp(-2*loss);picked=[];v=np.zeros(len(y));cost=1e30
 for j in range(6):
  obj=-np.log((v[:,None]+ll)/(j+1)+1.e-100).sum(0)+np.log(1+len(y))*(j+1)
  obj[picked]=np.inf;idx=int(obj.argmin())
  if obj[idx]>=cost:break
  picked.append(idx);v+=ll[:,idx];cost=float(obj[idx])
 return [pool[j] for j in picked],loss.mean(0).tolist()
class Library:
 def __init__(self):
  self.bank=list(range(10));self.history=[];self.revisions=[];self.version=0
 def develop(self,arm,rng):
  x,y=map(np.asarray,zip(*self.history));n=len(x);split=n*2//3
  if arm=='G':
   # Suppress durable trajectory access, leave the most recent block.
   x=x[-16:];y=y[-16:];split=len(x)*2//3
  incumbent=self.bank.copy()
  pool,design=synthesize(x[:split],y[:split],incumbent,rng,arm=='D')
  fitted,quality=choose(pool,x[split:],y[split:])
  selected,_=choose(list(range(x.shape[1])),x[split:],y[split:])
  if arm in ('B','H','I'):new=incumbent
  elif arm=='C':new=selected
  elif arm=='E':new=fitted
  else:new=fitted
  self.version+=int(incumbent!=new)
  self.revisions.append(dict(n=n,incumbent=incumbent,design=design,pool=pool,validation=quality,proposed=fitted,retained=new))
  self.bank=new
def plan(trees,x,actual,arm,b,remaining):
 # Local model evidence is rebuilt for each scene. Identical observations from
 # one scene count once. General structural contrast: change the motor register.
 predicted=outputs(trees,x)
 ref=x[:1].copy();ref[:,0]=0
 dependent=np.linalg.norm(predicted[0]-outputs(trees,ref)[0],axis=1)>.5
 rows=list(actual)
 sq=np.stack([np.sum((predicted[i]-actual[i])**2,axis=1) for i in rows])
 cost=np.log1p(sq/2).sum(0)
 w=np.exp(-2*(cost-cost.min()));w/=w.sum()
 mean=np.einsum('itd,t->id',predicted,w)
 value=(((predicted-mean[:,None])**2).sum(2)*w).sum(1)
 # Restrict search to the still available motor/time offers.
 valid=np.array(remaining)
 pick=int(valid[np.argmax(value[valid])]) if len(valid) else -1
 posterior=float(w@dependent)
 # Numerical identifiability test: project the efference column onto all other
 # available channels. If a linear substitute explains it, evidence for a
 # unique source is weaker. Resolution is one pixel. This is an engineered prior.
 motor=x[:,:, :][:,0].reshape(-1)
 other=x[:,1:].transpose(0,2,1).reshape(len(motor),-1)
 residual=motor-other@np.linalg.lstsq(other,motor,rcond=1.e-7)[0]
 energy=float(residual@residual)
 separation=energy/(energy+1.)
 support=float(np.exp(-np.min(sq.mean(0))/8))
 raw=posterior
 if arm!='F':posterior=.5+(raw-.5)*separation*support
 # Return all predictions, including unused alternatives, for passive audit.
 return dict(weights=w,dependent=dependent,output=mean,spread=value,proposal=pick,posterior=posterior,raw=raw,separation=separation,support=support,
     failure=float(np.min(sq.mean(0))),hypotheses=predicted)



