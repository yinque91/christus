"""Experience-driven bounded graph. No evaluator imports or labels.
Node IDs address input or previously discovered numeric channels only."""
import numpy as np
from methodspace5 import evaluate
def loss(p,y):return np.mean((p-y)**2)
def fit(x,y):
 return np.linalg.solve(x.T@x+np.eye(x.shape[1])*1.0,x.T@y)
def fire(x,node):
 a,b,t,u=node
 return (x[:,a]>t).astype(float)*(2*(x[:,b]>u)-1)
def apply(x,nodes):
 for node in nodes:x=np.column_stack((x,fire(x,node)))
 return x
def candidates(x):
 # all ordered pairs of temporally available channels, including prior nodes
 c=np.median(x,0);t=np.where((c<=x.min(0))|(c>=x.max(0)),x.mean(0),c)
 h=(x>t).astype(float)
 i,j=np.where(~np.eye(x.shape[1],dtype=bool))
 m=h[:,i]*(2*h[:,j]-1)
 return m,[[int(a),int(b),float(t[a]),float(t[b])] for a,b in zip(i,j)]
def grow(x,y,rng,random=False):
 nodes=[];log=[];cut=len(y)*3//4
 for step in range(12):
  old=fit(x[:cut],y[:cut]);err=y-x@old
  v,c=candidates(x[:cut])
  rank=((v.T@err[:cut])**2).sum(1)/(1+(v*v).sum(0))
  valid=np.where((np.count_nonzero(v,axis=0)>=4)&np.array([r not in nodes for r in c]))[0]
  if not len(valid):break
  k=int(rng.choice(valid)) if random else int(valid[np.argmax(rank[valid])])
  node=c[k];xn=np.column_stack((x,fire(x,node)))
  new=fit(xn[:cut],y[:cut]);before=loss(err[cut:],0);after=loss(xn[cut:]@new,y[cut:])
  # discarded hypotheses must not force identical re-proposal
  rec=dict(round=step,prior=len(nodes),node=node,score=rank[k],candidateCount=len(rank),source=np.flatnonzero(v[:,k]),before=before,after=after,weights=new,keep=bool(after<before),counter=np.where(np.sum((xn[cut:]@new-y[cut:])**2,1)>np.sum(err[cut:]**2,1))[0]+cut)
  log.append(rec)
  if not rec['keep']:
   if random:continue
   # Retain a search-only graph until the best validated prefix is chosen.
  x=xn;nodes.append(node)
 if not random and log:
  best=int(np.argmin([log[0]['before']]+[a['after'] for a in log]))
  nodes=nodes[:best]
  for i,a in enumerate(log):a['selected']=i<best
 return nodes,log
class Graph:
 def __init__(self,x,y,n):
  self.mu=x.mean(0);self.scale=x.std(0);self.scale[self.scale<1e-7]=1
  self.x=z=self.norm(x);self.y=y;self.width=z.shape[1]
  g=np.random.default_rng([n,918]);self.nodes,self.trace=grow(z,y,g)
  self.random,self.rtrace=grow(z,y,g,True)
  self.proj=g.normal(size=(self.width,12))/np.sqrt(self.width)
  self.dsl=[(i%6,*map(int,g.choice(self.width,2,replace=False))) for i in range(12)]
  self.coef={a:fit(self.features(z,a),y) for a in ['full','parameter','fixed','random','general']}
 def norm(self,x):return (x-self.mu)/self.scale
 def features(self,z,a):
  if a in ['full','removed','restored']:return apply(z,self.nodes)
  if a=='random':return apply(z,self.random)
  if a=='general':return np.column_stack((z,np.tanh(z@self.proj)))
  if a=='fixed':return np.column_stack([z]+[evaluate(t,z,{}) for t in self.dsl])
  return z
 def predict(self,x,a='full',drop=None):
  z=self.norm(x)
  if drop is not None:
   for j,node in enumerate(self.nodes):z=np.column_stack((z,fire(z,node) if j!=drop else np.zeros(len(z))))
   return z@self.coef['full']
  h=self.features(z,a)
  if a=='removed':h[:,self.width:]=0
  return h@self.coef['full' if a in ('removed','restored') else a]
def propose(pred,post,counts):
 # dispersion between action-dependent and shared-change forecasts
 separation=np.sum((pred-pred.mean(0))**2,1)
 return post*(1-post)*separation/(1+counts)

