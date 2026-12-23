"""Four bounded physical micro-environments. No score, target or agent input other than pixels."""
import numpy as np
Y,X=np.mgrid[:60,:96]
class Scene:
 def __init__(self,seed,kind):
  g=np.random.default_rng(seed+90000*kind)
  self.kind=kind;self.t=0
  self.p=g.uniform([23.,18.],[70.,40.],(3,2))
  self.v=g.uniform(-2.,2.,(3,2))
  self.size=g.uniform(4,7,3);self.brightness=g.uniform(.39,.96,3)
  self.phase=g.uniform(0,6.28)
 def frame(self):
  x=.08+.05*((X//8+Y//8)%2)
  for i,((u,v),r,b) in enumerate(zip(self.p,self.size,self.brightness)):
   a=X-u;d=Y-v
   if self.kind==1:mask=(abs(a)<r)&(abs(d)<r*.7)
   elif self.kind==2:mask=(abs(a)+abs(d)<1.6*r)
   elif self.kind==3:mask=(a*a+d*d<1.5*r*r)&(a*a+d*d>.28*r*r)
   else:mask=a*a+d*d<r*r
   x[mask]=b
  if self.kind==3:x[:,40:55]=.26
  return np.round(255*x).astype('uint8')
 def step(self,a):
  k,u,v=a;delta=self.p-[u*96/1280,v*60/800]
  r=np.linalg.norm(delta,axis=1)[:,None]
  # Click pushes radially, scrolling imparts signed vertical momentum,
  # a moving pointer perturbs adjacent matter. No outcome is assigned utility.
  force=[np.zeros((3,2)),delta/(1+r)*14,np.array([0.,12.]),np.array([0.,-12.]),-delta*.4][k]
  self.v+=force*np.exp(-r/26)
  if self.kind==1:self.v[:,1]+=1.4
  if self.kind==2:
   c=self.p-[48,30];self.v+=-.06*c+.06*c[:,::-1]*[-1,1]
  if self.kind==3:self.v[:,0]+=np.sin(self.phase+self.t*.45)
  self.v*=.85;self.p+=self.v;self.t+=1
  if self.kind==3:self.p[:,0]%=96
  for j,dim in enumerate((96,60)):
   if self.kind==3 and not j:continue
   for edge,sign in [(8,1),(dim-9,-1)]:
    hit=(self.p[:,j]-edge)*sign<0
    self.p[hit,j]=edge
    self.v[hit,j]*=-.8
  return self.frame()

