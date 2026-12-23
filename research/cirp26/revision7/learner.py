"""Online model competition. Accepts only numerical sensor arrays and feedback."""
import numpy as np
def soft(x):
 a=np.exp(np.clip(x-x.max(),-60,0));return a/a.sum()
def init_features(m):
 x=m.x*m.scale+m.mu
 return np.median(x,axis=0),np.maximum(x.std(0),.01)
def features(m,x):
 mu,sd=init_features(m)
 v=np.clip((x-mu)/sd,-3,3)
 return np.column_stack([np.ones(len(v)),v])
class Rival:
 def __init__(self,m,mode='full'):
  self.mode=mode;self.W=np.zeros((5,21,2));self.cov=np.tile(np.eye(21),(5,1,1))
  self.t=0;self.links=[];self.changes=[]
  self.cut,self.scale=init_features(m)
  self.count=np.zeros((5,20,2));self.sum=np.zeros((5,20,2,2));self.loss=np.zeros(23)
  self.visits=np.zeros(5);self.edge=np.zeros((20,20,2));self.pair=(0,1)
  self.cells=np.zeros((5,20,20,4,3))
  self.loss[1:]=np.log1p(len(m.x))
  self.sources=[];self.memory=[]
 def candidates(self,prior,x):
  # independent context partitions and a dense online readout
  b=(x>self.cut).astype(int);a=np.arange(5)[:,None];f=np.arange(20)
  N=self.count[a,f,b];sm=self.sum[a,f,b]
  local=sm/(N[:,:,None]+.5)
  z=np.clip((x-self.cut)/self.scale,-3,3)
  h=np.column_stack((np.ones(5),z))
  linear=np.einsum('ij,ijk->ik',h,self.W)
  i,j=self.pair
  r=self.cells[np.arange(5),i,j,2*b[:,i]+b[:,j]]
  pairPred=r[:,:2]/(.5+r[:,2:])
  pred=np.concatenate([prior[:,None],linear[:,None],local,pairPred[:,None]],axis=1)
  weights=soft(-self.loss)
  if self.mode in ('fixed','noLong','linear','short'):weights=np.eye(23)[1]
  if self.mode=='frozen':weights=np.eye(23)[0]
  if self.mode=='remove':weights[0]=0;weights/=weights.sum()
  result=np.einsum('ijk,j->ik',pred,weights)
  spread=(((pred-result[:,None])**2).sum(2)*weights).sum(1)
  return dict(result=result,score=spread/(1+self.visits),pred=pred,w=weights,h=h,hit=b)
 def feedback(self,d,a,y,uid):
  if self.mode=='frozen':return
  self.t+=1;self.sources.append(uid);self.visits[a]+=1
  h=d['h'][a];err=d['pred'][a]-y
  energy=np.log1p(np.sum(err**2,1)/2)
  before=self.loss.argmin()
  self.loss=.93*self.loss+energy
  self.loss-=self.loss.min()
  after=self.loss.argmin()
  if before!=after:self.changes.append([self.t,int(before),int(after),uid])
  ii=np.arange(20);bits=d['hit'][a]
  self.count[a,ii,bits]+=1;self.sum[a,ii,bits]+=y
  if self.mode not in ('noLong','fixed','linear'):
   # Incremental residual association, no channel names, no target feature supplied.
   code=bits*2-1
   self.edge=.93*self.edge+np.outer(code,code)[:,:,None]*err[1]
   w=np.sum(self.edge**2,axis=2);np.fill_diagonal(w,-1)
   link=tuple(map(int,np.unravel_index(w.argmax(),w.shape)))
   if link!=self.pair:self.links.append([self.t,self.pair,link,uid])
   self.pair=link
   self.cells[a,ii[:,None],ii[None,:],2*bits[:,None]+bits[None,:]]+=np.r_[y,1]
  Q=self.cov[a];k=Q@h
  if self.mode=='fixed':self.W[a]-=.012*np.outer(h,err[1])
  else:
   self.W[a]-=np.outer(k,err[1])/(1+h@k)
   self.cov[a]=(Q-np.outer(k,k)/(1+h@k))/(1 if self.mode=='linear' else .96)
  if self.mode=='noLong':self.cov[a]=Q
 def snapshot(self):
  s={k:v for k,v in vars(self).items() if k not in ('memory','sources','cells')}
  # Full cell bank is recoverable from ordered action/feedback; retain active readout.
  i,j=self.pair;s['selectedCells']=self.cells[:,i,j];return s
def scorepack(m,x):
 p=m.predict(x.reshape(-1,20));return p.reshape(-1,5,2)
def mixeval(agent,p,x):
 # read-only, all motor alternatives under shared inputs
 a=np.arange(5)[None,:,None];j=np.arange(20)
 hit=(x>agent.cut).astype(int)
 u=agent.count[a,j,hit];sm=agent.sum[a,j,hit]/(.5+u[:,:,:,None])
 z=np.clip((x-agent.cut)/agent.scale,-3,3)
 h=np.concatenate((np.ones((*z.shape[:2],1)),z),axis=2)
 lin=np.einsum('bai,aij->baj',h,agent.W)
 w=agent.candidates(p[0],x[0])['w']
 i,k=agent.pair
 r=agent.cells[np.arange(5)[None,:],i,k,2*hit[:,:,i]+hit[:,:,k]]
 return w[0]*p+w[1]*lin+np.einsum('bank,n->bak',sm,w[2:-1])+w[-1]*r[:,:,:2]/(.5+r[:,:,2:])

