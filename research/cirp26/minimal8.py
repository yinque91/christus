"""Generic one-step recurrent sensory predictor. No world or mechanism imports."""
import numpy as np
class Dynamics:
 def __init__(self,seed,style):
  g=np.random.default_rng([seed,209]);self.style=style
  self.w=g.normal(0,.13,(10+5+2+1+20,20))
  self.v=g.normal(0,.09,(21,2))
  self.h=np.zeros(20);self.prev=np.zeros(2);self.t=0
  self.m=[np.zeros_like(self.w),np.zeros_like(self.v)]
  self.s=[v.copy() for v in self.m]
  self.avg=np.zeros(10);self.sq=np.ones(10)
 def look(self,x):
  z=np.clip((x-self.avg)/np.sqrt(self.sq),-3,3)
  u=np.column_stack([np.tile(z,(5,1)),np.eye(5),np.tile(np.r_[self.prev,1.,self.h],(5,1))])
  raw=np.tanh(u@self.w);alpha=1. if self.style=='ordinary' else .65
  state=self.h*(1-alpha)+raw*alpha
  h=np.column_stack([state,np.ones(5)])
  return h@self.v*5.,(u,raw,h,alpha)
 def accept(self,x,a,y,train=True):
  pred,(u,raw,h,alpha)=self.look(x)
  self.t+=1;self.h=h[a,:-1];self.prev=y/5.
  if not train:return
  err=(pred[a]-y)/5.
  dw=np.outer(u[a],(self.v[:-1]@err)*(1-raw[a]**2)*alpha)
  dv=np.outer(h[a],err)
  for j,(w,g) in enumerate(((self.w,dw),(self.v,dv))):
   self.m[j]=.9*self.m[j]+.1*g;self.s[j]=.99*self.s[j]+.01*g**2
   w-=.008*(self.m[j]/(1-.9**self.t))/(np.sqrt(self.s[j]/(1-.99**self.t))+1e-7)
  r=1/(self.t+1);d=x-self.avg;self.avg+=d*r;self.sq=(1-r)*(self.sq+r*d*d)

