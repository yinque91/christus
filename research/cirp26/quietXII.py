"""Memory-only dynamics. Interface accepts no task, environment, time, identity, test results or RNG."""
import numpy as np
class Offline:
 def __init__(self,U,L,W):
  self.U=np.array(U,float,copy=True);self.L=np.array(L,float,copy=True)
  self.W=W.copy()
  self.x=self.U[-1].copy()
  self.center=self.U.mean(0)
  self.scale=np.sqrt(self.U.var(0)+1/self.U.shape[0])
  self.Z=(self.U-self.center)/self.scale
  self.norm=np.sum(self.U*self.U,1)
  # Minimum-norm change at a memory vector, evaluated on other records only.
  self.K=self.U@self.U.T/self.norm[None,:]
  np.fill_diagonal(self.K,0.)
  self.K[0]=0.
 def offers(self,local=True):
  # Associates a present internal state with empirical successor states.
  h=(self.x-self.center)/self.scale
  a=-np.sum((self.Z[:-1]-h)**2,axis=1)/(2*np.sqrt(len(h)))
  if not local:a*=0
  prob=np.exp(a-a.max());prob/=prob.sum()
  weights=np.r_[0.,prob]
  D=self.L-self.U@self.W
  # Expected squared risk-prediction change if a given experience is reactivated.
  cross=self.K.T@(weights[:,None]*D)
  cost=(self.K*self.K).T@weights
  value=(2*np.sum(cross*D,axis=1)-cost*np.sum(D*D,axis=1))/D.shape[1]
  return D,value,weights,prob@self.U[1:]
 def tick(self,local=True,force=None):
  D,g,w,nextCue=self.offers(local)
  # A null operation leaves predictions unchanged. Ties go to no write.
  j=int(np.argmax(np.r_[0.,g]))-1 if force is None else force
  info=dict(index=j,cue=self.x,g=g,association=w,pre=self.W.copy(),residual=D[j] if j>=0 else None)
  if j>=0:self.W+=np.outer(self.U[j],D[j])/self.norm[j]
  self.x=nextCue
  return info

