"""Prequential reliability and evidence for missing predictive mass."""
import numpy as np
class Calibrator:
 def __init__(self):
  self.odds=None;self.u=np.array([.5,.5]);self.losses=[];self.raw=[];self.past=[]
 def predict(self,p):
  if self.odds is None:self.odds=np.zeros(len(p)+1);self.odds[-1]=-np.log(len(p))
  h=self.odds;w=np.exp(h-h.max());w/=w.sum()
  pool=self.u[1]/self.u.sum()
  result=w@np.r_[p,pool]
  return dict(p=result,missing=w[-1],w=w,models=p,alternative=pool,prior=p.mean())
 def learn(self,r,y):
  v=np.r_[r['models'],r['alternative']]
  likelihood=np.log(np.where(y,v,1-v))
  self.odds=.92*self.odds+likelihood
  self.u=.94*self.u+np.array([1-y,y]);self.losses.append(likelihood);self.past.append(int(y))
def design(h,posterior,variance,hist,counts,style,tie):
 w=posterior
 mean=w@h
 spread=w@(h-mean)**2
 if style=='fixed':return np.var(h,axis=0)
 if style=='count':return -counts
 if style=='random':return tie
 if style=='planner':
  def entropy(p):
   p=np.clip(p,1e-9,1-1e-9)
   return -p*np.log2(p)-(1-p)*np.log2(1-p)
  return entropy(mean)-w@entropy(h)
 return spread/(variance+.01)/(1+counts)*(1+hist)

