from cirp import *
class Regulation:
 def __init__(self):
  self.fast=np.zeros(6);self.mid=self.fast.copy();self.long=self.fast.copy()
  self.transition=np.zeros((13,6));self.pending=np.zeros(13)
  self.innovation=np.zeros(6);self.n=0
 def project(self):
  return np.r_[self.fast-self.mid,self.mid-self.long,self.innovation,self.pending@self.transition]
 def observe(self,delta,cost,effort,prior):
  x=np.r_[np.mean(abs(delta)),np.std(delta),np.max(abs(delta)),np.mean(delta),cost/(1+cost),effort/(1+effort)]
  self.innovation=x-self.pending@self.transition
  if self.n:
   self.transition+=np.outer(self.pending,self.innovation)/(1+self.pending@self.pending)
  for state,alpha in [(self.fast,.6),(self.mid,.12),(self.long,.015)]:state+=alpha*(x-state)
  self.pending=np.r_[1,prior];self.n+=1
class Coordination:
 def __init__(self):
  self.link=np.eye(D);self.conflict=np.zeros(D);self.last=np.zeros(D)
 def adapt(self,latent):
  self.conflict=latent-self.last@self.link
  self.link+=.15*np.outer(self.last,self.conflict)/(1+self.last@self.last)
  self.last=latent.copy()
 def input(self,core,previous):
  return np.r_[core,self.last@self.link,self.conflict,previous[:8]]

