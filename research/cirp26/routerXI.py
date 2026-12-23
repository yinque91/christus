"""Contextual error forecasting. No event labels, trigger, schedule, identity or environmental code."""
import numpy as np
class Router:
 def __init__(self):
  self.P=np.eye(24)/3;self.W=np.zeros((24,3));self.prev=np.zeros(3)
  self.sum=np.zeros(3);self.n=0
 def input(self,x,reg,est):
  return np.r_[1.,np.tanh(x[:10]/[48,30,160,40,40,.01,16,16,3,3]),np.tanh(reg[:6]),est[:2],np.tanh(est[7:]),self.prev]
 def update(self,u,l):
  v=self.P@u;k=v/(1+u@v)
  self.W+=np.outer(k,l-u@self.W);self.P-=np.outer(k,v)
  self.prev=l;self.sum+=l;self.n+=1
 def decision(self,u,arm):
  f=u@self.W
  if arm=='mean':f=self.sum/max(1,self.n)
  return (0 if arm=='native' else int(np.argmin(f))),f
def risk(pred,y):
 e=np.mean((pred-y)**2,axis=-1)
 return e/(1+e)
def alternative(bank,x,v):
 return bank.infer(x,v,trim=True)['pred']
def choose(p,o,m,r,arm):
 b,x,v,opts,h,a,s=o
 base=h['pred'];z=m.predict(x,b.reg.project(),base)
 u=r.input(x,b.reg.project(),z[0]);k,f=r.decision(u,arm)
 # Only the selected readout can contribute before the action.
 if k==0:pred=base
 elif k==1:pred=alternative(p.bank,x,v)
 else:pred=base+z[1]
 # variance of competing forecasts in the same movement units
 score=h['score']+.25*np.sum((pred-base)**2,axis=1)
 ix=a if arm=='passive' else int(np.lexsort((s,score))[-1])
 return dict(k=k,f=f,base=base,p=pred,a=ix,native=a,score=score,orig=h['score'],support=s,u=u,z=z[0],rec=b.retrieved),z
def observe(p,o,m,r,arm,d,z,y):
 a=d['a'];q=alternative(p.bank,o[1],o[2])
 pred=np.stack([d['base'][a],q[a],d['base'][a]+z[1][a]])
 l=risk(pred,y)
 if arm!='frozen':r.update(d['u'],l)
 m.update(z,a,y,d['base'],[0,0])
 d.update(y=y,loss=l,alternatives=pred)

