from sensing import *
from dynamics import Regulation,Coordination
import json,copy
from types import SimpleNamespace
class Cortex:
 def __init__(self,seed=61993,mode='learn'):
  self.net=Net(seed,mode);self.eye=Retina(seed);self.mem=Episodes()
  self.reg=Regulation();self.coord=Coordination()
  self.world=Ridge(64);self.pred=np.zeros(40);self.previous=np.zeros(40)
  self.core=np.zeros(8);self.body=np.zeros(7);self.error=np.zeros(40)
  self.context=np.zeros(40);self.audio=np.zeros(12);self.linguistic=np.zeros(12)
  self.cycle=0;self.mode=mode;self.off=();self.cost=0.;self.effort=0.
 def hear(self,data):
  # Spectral features or raw mono samples. Separate timestamps from video.
  x=np.asarray(data,float)
  if x.size>40:x=np.log1p(abs(np.fft.rfft(x))[:40])
  self.audio=self.net.event({H:x,C:self.net.z[C],W:self.net.z[W],M:self.net.z[M]},self.off)[H].copy()
 def prepare(self,pic):
  off=set(self.off);n=self.net
  now=tiles(pic);self.now=now;hist,err,token=self.eye.see(pic) if V not in off else (np.zeros(16),np.zeros(40),-1)
  if V in off:now=self.now=np.zeros(40)
  self.symbol=token
  reg=n.z[R] if R not in off else np.zeros(D)
  recalled,self.retrieved=self.mem.recall(n.z[V]+reg+n.z[K]) if M not in off else (np.zeros(40),-1)
  inputs={V:now-self.previous+now-.5,B:np.r_[self.body,self.cost,self.effort,self.core],
    A:np.r_[self.body,self.eye.speed.ravel(),self.eye.loc.ravel(),n.z[W]],
    M:recalled,R:self.reg.project(),W:self.error,
    C:np.r_[hist,self.eye.pairs[token]/max(1,self.eye.pairs[token].sum()),self.eye.graph.ravel()[:8]],
    K:self.coord.input(self.core,self.context)}
  if V in off:inputs[A]=self.body;inputs[C]=np.zeros(40)
  if self.audio.any() and H not in off:inputs[H]=self.audio
  if self.linguistic.any() and L not in off:inputs[L]=self.linguistic
  z=n.event(inputs,off)
  # Spatially varying gain from recurrent visual, regulatory and memory signals.
  gates=np.resize(z[R]+z[M]+z[K],40)
  self.attention=np.exp(np.clip(gates+err,-4,4));self.attention/=self.attention.mean()
  if M not in off:self.mem.encode(z[V]+z[R]+z[K],now,self.cycle)
  if K not in off:self.coord.adapt(z[W]+z[C]+z[M])
  self.context=np.r_[z[K],z[W],z[A],z[B][:4]]
  self.previous=now.copy()
 def feature(self,a):
  z=self.net.z;motor=effector(a)
  if A in self.off:motor*=0
  if self.mode=='fixed':
   base=np.r_[self.now,self.now.mean(),self.now.std(),abs(self.error).mean(),self.now.min(),self.now.max(),self.now.ptp() if hasattr(self.now,'ptp') else np.ptp(self.now),self.now[:2]]
  else:
   base=np.r_[self.context,z[C][:4],z[V][:4]]
  interaction=motor*(1+np.tanh(base[:7]+z[R][:7])) if self.mode!='fixed' else motor
  return np.r_[1.,base,motor,interaction,self.now.mean()]
 def predict(self,a):
  x=self.feature(a)
  if W in self.off:return self.now.copy(),0.
  p=np.clip(self.now+self.world.predict(x),0,1)
  return p,float(research@example.invalid@x)
 def select(self,options):
  scores=[];preds=[]
  for a in options:
   p,var=self.predict(a);preds.append(p)
   # Posterior predictive design variance and learned spatial differences, no rewards.
   scores.append(float(np.log1p(var)+np.mean(((p-self.now)*self.attention)**2)))
  idx=int(np.argmax(scores)) if A not in self.off else 0
  return idx,np.array(scores),np.array(preds)
 def learn(self,a,after,cost=0.,effort=0.):
  actual=tiles(after) if V not in self.off else np.zeros(40)
  self.pred=self.predict(a)[0]
  self.error=actual-self.pred
  if W not in self.off:self.world.update(self.feature(a),actual-self.now,1./(1+np.linalg.norm(self.net.z[R])))
  if R not in self.off:self.reg.observe(self.error,cost,effort,self.net.z[K])
  self.body=effector(a) if B not in self.off else np.zeros(7)
  self.cost=float(cost);self.effort=float(effort);self.cycle+=1
  return float(abs(self.error).mean())
 def dump(self,path):
  arrays={}
  for key,obj in vars(self).items():
   if hasattr(obj,'__dict__'):
    for name,x in vars(obj).items():arrays[key+'.'+name]=x
   else:arrays[key]=obj
  np.savez_compressed(path,**arrays)
 @classmethod
 def restore(cls,path):
  model=cls()
  with np.load(path,allow_pickle=False) as z:
   for k in z.files:
    target,attr=(getattr(model,k.split('.')[0]),k.split('.')[1]) if '.' in k else (model,k)
    x=z[k];setattr(target,attr,x.item() if not x.ndim else tuple(map(int,x)) if k=='off' else x)
  return model
def archive():
 return sorted(Path('../Sight07/transfer-b610cfb3').glob('frame*.png'))
def init(core,mode='learn'):
 b=Cortex(mode=mode);b.core=np.array(core)
 return b

