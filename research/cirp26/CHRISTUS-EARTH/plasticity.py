from core import Core
from base import *
class Trace:
 def __init__(self,n,capacity):
  self.k=capacity;self.i=0;self.n=n
  self.book=np.zeros((n,capacity,17));self.mass=np.zeros((n,capacity));self.prev=np.zeros((n,17))
 def access(self,x):
  # sensory fragments, contact/displacement and delayed signal traces; no true coordinates
  key=np.column_stack([x[:,:40:5],x[:,40:46],x[:,48:51]])
  if not self.k:return key*0,np.zeros(self.n)
  score=-np.mean((self.book-key[:,None,:])**2,axis=2)*9
  self.mass*=.978
  a=np.exp(score)*self.mass
  w=a/(1+a.sum(1,keepdims=True))
  rec=np.einsum('nk,nkd->nd',w,self.book)
  self.mass+=.1*w
  self.book[:,self.i]=.7*key+.3*self.prev
  self.prev=key;self.mass[:,self.i]=1;self.i=(self.i+1)%self.k
  return rec,np.mean((key-rec)**2,axis=1)
class Development:
 def __init__(self,ids,capacity=20,mode='both'):
  c=self.core=Core(ids);self.mode=mode;self.memory=Trace(c.n,capacity)
  self.mean=c.h.copy();self.fast=np.zeros_like(c.h);self.slow=np.zeros_like(c.weights)
  self.last=np.zeros_like(c.h);self.edits=np.zeros(c.n,dtype=int)
  self.readerr=np.zeros(c.n);self.previous=np.zeros((c.n,52));self.Wdelta=np.zeros(c.n)
 def update(self,x):
  c=self.core;rec,self.readerr=self.memory.access(x)
  z=np.column_stack((x,rec))
  if self.mode=='noBody':z[:,42:52]=0
  c.lastZ=z;past=c.h
  voltage=c.forward(z,self.mode=='cut')
  self.previous=x
  self.last=c.h-past
  # pre-synaptic low pass lag and post-synaptic deviation. Bounded covariance.
  self.mean+=.018*(c.h-self.mean)
  post=np.tanh(6*(c.h-self.mean))
  pre=self.fast.copy();self.fast+=.21*(np.tanh(6*(past-self.mean))-self.fast)
  events=[];self.Wdelta.fill(0)
  for i in range(0,c.n,32):
   sl=slice(i,i+32);w=c.weights[sl];ix=c.pre[sl]
   corr=np.take_along_axis(pre[sl],ix,axis=1)*post[sl][:,c.post]
   s=self.slow[sl];s+=.04*(corr-s)
   if self.mode in ('both','weight','noBody','noAudio','noMemory','cut','constant'):
    delta=.003*(s-abs(s)*w/.35)
    w+=delta;self.Wdelta[sl]=np.linalg.norm(delta,axis=1)
  if self.mode in ('both','structure','noBody','noAudio','noMemory','cut'):
   # One competing dendritic field per organism. No required edit and no task signal.
   for u in range(c.n):
    dst=int(abs(post[u]-self.last[u]).argmax())
    a=c.start[dst];b=c.start[dst+1] if dst<199 else len(c.post)
    incoming=c.pre[u,a:b];weights=c.weights[u,a:b]
    score=np.abs(pre[u]*post[u,dst]);score[incoming]=-1;score[dst]=-1
    src=int(score.argmax());old=int(np.argmin(abs(weights)+abs(self.slow[u,a:b])))
    j=int(a+old);bound=abs(weights[old])+abs(self.slow[u,j])
    if score[src]>bound and score[src]>.01:
     previous=int(incoming[old]);before=float(weights[old])
     # conserve absolute synaptic weight under turnover
     incoming[old]=src;weights[old]=np.copysign(abs(before),pre[u,src]*post[u,dst])
     self.edits[u]+=1;self.slow[u,j]=0
     events.append((u,dst,j,previous,src,before,float(weights[old]),float(score[src]),float(bound)))
  return voltage,events
if __name__=='__main__':
 d=Development([0,0]);g=np.random.default_rng(62);p=d.core.pre.copy()
 for t in range(64):d.update(g.normal(0,.5,(2,52)))
 c=d.core
 assert abs(c.weights).max()<=.35 and (c.pre!=p).any() and not np.array_equal(c.weights[0],c.weights[1])
 for u in range(2):assert len(np.unique(c.post*200+c.pre[u]))==len(c.post)
 mem=Trace(1,2);x=np.ones((1,52));mem.access(x);mem.access(-x);mem.access(-x)
 assert mem.i==1 and mem.book.max()<0
 dump(DATA/'stage5.json',dict(changed=(c.pre!=p).sum(1),turnover=d.edits,maxWeight=abs(c.weights).max()))
 print(d.edits,(c.pre!=p).sum(1))
