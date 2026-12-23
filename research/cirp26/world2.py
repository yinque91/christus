"""Isolated evaluator. Only rendered frames and a generic motor menu cross to the learner."""
import numpy as np
Y,X=np.mgrid[:60,:96]
def draw(point,shape,radius,tone,bg):
 x=X-point[0];y=Y-point[1];r=radius
 if shape==0:mask=x*x+y*y<=r*r
 if shape==1:mask=(abs(x)<=r)&(abs(y)<=r*.65)
 if shape==2:mask=abs(x)+abs(y)<=r*1.4
 if shape==3:mask=(x*x+y*y<=1.5*r*r)&(x*x+y*y>=.21*r*r)
 pic=np.full(X.shape,bg,dtype=np.uint8);pic[mask]=tone
 if shape==3:pic[:,46:49]=bg
 return pic
class Bench:
 def __init__(self,seed,domain,block):
  self.domain=domain
  g=np.random.default_rng(seed)
  # A distinct, unknown actuator coupling for every parent pair.
  self.table=np.vstack([np.zeros(2),g.permutation([[0.,5.],[0.,-5.],[5.,0.],[-5.,0.]])])
  self.g=np.random.default_rng([seed,domain,block,510])
 def sample(self):
  g=self.g;k=self.domain
  p=g.integers([20,17],[76,43]);v=g.integers(-3,4,2)
  state=g.integers(2);other=state if g.random()<(.80 if not k else .2) else 1-state
  tone=int(g.integers(126,159)+state*82);bg=int(g.integers(8,15)+other*25)
  radius=int(g.integers(4,8))
  drift=v.astype(float)+g.normal(0,.36,2)
  if k==1:drift[1]+=1.35
  if k==2:drift+=np.array([30-p[1],p[0]-48])*.07
  if k==3:drift[0]+=np.sin(p[1]/5)*1.8
  # Exogenous variation shared by all counterfactual twins.
  drift=np.rint(drift)
  effects=self.table*(2*state-1)
  self.outcome=p+drift+effects
  self.args=(k,radius,tone,bg)
  self.truth=dict(p=p,v=v,free=drift,effects=effects,mode=state,distractor=other)
  return np.stack([draw(p-v,*self.args),draw(p,*self.args)])
 def apply(self,index):
  return draw(self.outcome[index],*self.args)
 def twin(self,index):
  return draw(self.outcome[index],self.domain,self.args[1],self.args[2],50-self.args[3])

