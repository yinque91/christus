"""Numerical forecast of performance. Input interface has no identity, seed, labels, time or score."""
import numpy as np
class Model:
 def __init__(self,mode='own'):
  self.mode=mode
  self.inv=np.eye(32)/6;self.w=np.zeros((32,9))
  self.rv=np.eye(32)/6;self.r=np.zeros((32,2))
  self.last=np.zeros(6);self.total=np.zeros(9);self.n=0
  self.risk=np.zeros(2)
 def feature(self,x,reg,p):
  v=np.tanh(x[:10]/[48,30,160,40,40,.01,16,16,3,3])
  if self.mode=='env':u=np.r_[1.,v,np.zeros(21)]
  else:u=np.r_[1.,v,np.tanh(reg[:5]),np.tanh(p.flatten()/5),self.last]
  if self.mode=='plain':u=np.tanh(u@np.cos(np.outer(np.arange(1,33),np.arange(1,33)))/4)
  h=np.tile(u,(5,1))
  h[:,11:16]=np.eye(5)
  h[:,16:26]=np.repeat(v[2]*np.eye(5),2,axis=1)
  return u,h
 def predict(self,x,reg,p):
  u,h=self.feature(x,reg,p);z=u@self.w
  est=z.copy();est[:2]=np.clip(z[:2],0,1)
  est[2:7]=np.clip(z[2:7],0,1)
  return est,h@self.r,u,h
 def update(self,o,a,y,p,gain):
  _,dr,u,h=o;residual=y-p[a];e=np.mean(residual**2)
  t=np.r_[e<=1,e/(1+e),np.eye(5)[a],gain]
  for x,w,m,target in [(u,self.w,self.inv,t),(h[a],self.r,self.rv,residual)]:
   b=m@x;k=b/(1+x@b)
   w+=np.outer(k,target-x@w);m-=np.outer(k,b)
  self.last=np.r_[t[1],np.eye(5)[a]]
  self.total+=t;self.n+=1
  self.risk=.96*self.risk+np.log1p([e,np.mean((residual-dr[a])**2)])
  return t
 def mix(self,p,d,s):
  v=np.exp(self.risk.min()-self.risk);c=v[1]/v.sum()
  return p+c*d,s+c*(1-c)*np.sum(d**2,axis=1)
def feed(m,r):
 x,reg,p,y=[np.array(r[k]) for k in ('x','reg','pred','y')]
 return m.update(m.predict(x,reg,p),r['a'],y,p,r.get('gain',[0,0]))
def initModels(log):
 ms=[Model(),Model('env'),Model('plain')]
 for m in ms:
  for r in log:feed(m,r)
 return ms

