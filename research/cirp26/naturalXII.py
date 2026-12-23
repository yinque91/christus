import numpy as np
from quietXII import Offline
class Recall(Offline):
 def __init__(self,U,L,r):
  super().__init__(U,L,r.W)
  # Same single-event influence as the fitted Phase XI router. Do not count an old event as new precision.
  v=self.U@r.P.T
  self.step=v/(1+(v*self.U).sum(1)[:,None])
  self.K=self.U@self.step.T
  np.fill_diagonal(self.K,0.)
  self.K[0]=0.
 def tick(self,local=True,force=None):
  D,g,w,nextCue=self.offers(local)
  j=int(np.argmax(np.r_[0.,g]))-1 if force is None else force
  info=dict(index=j,cue=self.x,g=g,association=w,pre=self.W.copy(),residual=D[j] if j>=0 else None)
  if j>=0:self.W+=np.outer(self.step[j],D[j])
  self.x=nextCue
  return info
def rest(u,l,r,steps,local=True,schedule=None):
 a=Recall(u,l,r);log=[];states=[a.W.copy()]
 for t in range(steps):
  log.append(a.tick(local,None if schedule is None else schedule[t]))
  states.append(a.W.copy())
 return states,log,a.x

