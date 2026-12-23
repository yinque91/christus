"""Numeric model competition. Inputs are sensor arrays, prior state, energy offers, command and feedback."""
import numpy as np
from itertools import combinations
from formation import sight,partition
def sense(batch):
 x=batch.astype(float);b=np.median(x,axis=(-2,-1),keepdims=True)
 z=abs(x-b);w=np.maximum(z-z.std((-2,-1),keepdims=True),0)
 w/=np.maximum(w.sum((-2,-1),keepdims=True),1e-12)
 u=w.sum(-2)@np.arange(x.shape[-1]);v=w.sum(-1)@np.arange(x.shape[-2])
 a=w[:,1];f=x[:,1]
 return np.stack([u[:,1],v[:,1],(a*f).sum((1,2)),f.mean((1,2)),f.std((1,2)),(a*a).sum((1,2)),
   (a.sum(-2)*(np.arange(x.shape[-1])-u[:,1,None])**2).sum(1),
   (a.sum(-1)*(np.arange(x.shape[-2])-v[:,1,None])**2).sum(1),u[:,1]-u[:,0],v[:,1]-v[:,0]],axis=1)
def entropy(p):
 p=np.clip(p,1e-14,1-1e-14)
 return -p*np.log2(p)-(1-p)*np.log2(1-p)
def grammar(d):
 # Reuse primitive partitions plus Boolean combinations, including both polarities.
 terms=[(i,i,0) for i in range(d)]
 for i,j in combinations(range(d),2):
  terms.extend([(i,j,k) for k in (1,2,3,4)])
 return np.array(terms)
def propositions(x,cut,terms):
 y=x>cut
 i,j,k=terms.T;a=y[:,i];b=y[:,j]
 return np.select([k==0,k==1,k==2,k==3],[a,a^b,a&b,a&~b],default=~a&b).astype(float)
def old_structure(p):
 # Derive response classes from the old best supported *observable* partition.
 bank=p.bank
 l=bank.loss[:,:11].copy();l[:,0]=np.inf;l[:,1:][:,~bank.active[:10]]=np.inf
 offset,key=np.unravel_index(l.argmin(),l.shape)
 records=np.asarray(bank.x)[:,:10]
 f=records[:,key-1]>bank.cut[key-1];commands=np.array(bank.act)
 y=np.array(bank.y)-offset*np.array(bank.drift)
 templates=np.zeros((2,5,2));ns=np.zeros((2,5))
 for i in range(2):
  for a in range(5):
   mask=(f==i)&(commands==a);ns[i,a]=mask.sum()
   if mask.any():templates[i,a]=y[mask].mean(0)
   else:templates[i,a]=y[commands==a].mean(0) if (commands==a).any() else 0
 return int(key-1),int(offset),templates,ns
class Search:
 def __init__(self,p,arm,first):
  self.arm=arm;self.terms=grammar(first.shape[1])
  self.key,self.offset,self.templates,self.ns=old_structure(p)
  self.cut=p.bank.cut[:10].copy()
  self.old=self.templates.copy()
  self.mass=np.zeros((len(self.terms),2))
  self.mass[:,0]=1.0/(len(self.mass)*2);self.mass[self.key,0]+=.5
  self.mass[:,1]=self.mass[:,0];self.mass/=self.mass.sum()
  # Beta reliability statistics encode support, contradictions and residual uncertainty.
  self.hit=np.ones_like(self.mass)*.5
  self.total=np.ones_like(self.mass)
  self.hit[self.key,0]+=len(p.bank.ids);self.total[self.key,0]+=len(p.bank.ids)
  self.mass[self.key,0]+=.5;self.mass/=self.mass.sum()
  if arm=='G':
   self.hit[:]=.5;self.total[:]=1;self.mass[:]=1/self.mass.size
   self.cut=partition(first)[0];self.templates.fill(0);self.ns.fill(0);self.key=0;self.offset=1
  self.n=np.zeros(5);self.err=np.zeros(5);self.sum=np.zeros((5,2));self.events=[]
 def view(self,x):
  bits=propositions(x,self.cut,self.terms)
  reliability=self.hit/self.total
  prob=(1-reliability)[None,:,0]+bits*(2*reliability[None,:,0]-1)
  flipped=1-((1-reliability)[None,:,1]+bits*(2*reliability[None,:,1]-1))
  likelihood=np.stack([prob,flipped],axis=-1)
  weights=self.mass.copy()
  if self.arm in ('D','E','H'):
   weights.fill(0);weights[self.key,0]=1.
  mean=(likelihood*weights).sum((1,2))
  if self.arm=='H':mean=bits[:,self.key]
  disagreement=np.maximum(0.,entropy(mean)-(entropy(likelihood)*weights).sum((1,2)))
  gain=(self.templates[1]-self.templates[0])
  reliability_act=np.sum(gain*gain,axis=1)
  quality=reliability_act/(reliability_act+2.)
  displacement=self.templates[0][None]+mean[:,None,None]*gain[None]
  if self.arm=='I':
   displacement[:]=self.sum/np.maximum(1,self.n)[:,None]
  return bits,likelihood,mean,disagreement,quality,displacement
 def select(self,x,cost,random_ix,support):
  bits,prob,p,info,q,y=self.view(x)
  # Evaluate how much observations would distinguish the current explanations.
  curious=info[:,None]*q[None,:]/cost
  count=np.broadcast_to(1/(1+self.n),cost.shape)/cost
  residual=np.broadcast_to((self.err+1)/(self.n+1),cost.shape)/cost
  scores=curious
  if self.arm in ('F','E','G','H','I'):scores=count
  if self.arm=='D':scores=residual
  if not np.any(scores>1e-12):scores=count
  choice=int(np.lexsort((support.ravel(),scores.ravel()))[-1])
  if self.arm=='B':choice=int(random_ix)
  return dict(choice=choice,scores=scores,p=p,spread=info,pred=y,discrimination=curious,naive=count)
 def feedback(self,x,a,change):
  bits,L,p,_,q,y=self.view(x[None])
  residual=change-self.offset*x[8:10]
  delta=self.templates[:,a]-residual
  sq=np.sum(delta*delta,axis=1)
  vote=1/(1+np.exp(np.clip((sq[1]-sq[0])/4,-40,40)))
  prior=self.mass.copy();loss=float(np.linalg.norm(y[0,a]-residual))
  # Soft Bayes factors; the observation is never a given class label.
  like=vote*L[0]+(1-vote)*(1-L[0])
  satisfied=vote*bits[0]+(1-vote)*(1-bits[0])
  good=np.stack([satisfied,1-satisfied],axis=-1)
  update=self.mass*like;update/=max(update.sum(),1e-200)
  if self.arm!='H':
   if self.arm not in ('E','D','I'):self.mass=update
   self.hit+=q[a]*good;self.total+=q[a]
   self.err[a]+=loss;self.n[a]+=1;self.sum[a]+=residual
   if self.arm=='G':
    # No archive. Reconstruct unordered centroids per effector from current outcomes.
    j=int(np.argmin(sq))
    if not self.ns[0,a]:j=0
    elif not self.ns[1,a]:j=1
    self.ns[j,a]+=1;self.templates[j,a]+=(residual-self.templates[j,a])/self.ns[j,a]
  self.events.append((a,change.tolist()))
  return dict(residual=residual,loss=loss,vote=float(vote),evidence=like,KL=float(np.sum(self.mass*np.log2(np.maximum(self.mass,1e-200)/np.maximum(prior,1e-200)))))

