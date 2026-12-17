from cirp import *
from PIL import Image
from pathlib import Path
def pixels(p):
 with Image.open(p) as im:
  im=im.convert('L').resize((96,60),Image.Resampling.BOX)
  return np.asarray(im,dtype=float)/255.
def tiles(pic):
 return pic.reshape(5,12,8,12).mean((1,3)).ravel()
def fields(pic):
 blocks=pic.reshape(5,12,8,12).transpose(0,2,1,3).reshape(40,12,12)
 return blocks.reshape(40,3,4,3,4).mean((2,4)).reshape(40,9)
def targets(pic):
 # Surface contrast extrema only, inside the VM work area.
 blocks=pic.reshape(5,12,8,12).transpose(0,2,1,3).reshape(40,12,12)
 candidates=[]
 for i in np.argsort(-blocks.std((1,2)),kind='stable')[:4]:
  b=blocks[i];a=np.abs(b-b.mean())
  if not a.sum():continue
  y,x=np.average(np.indices(b.shape).reshape(2,-1),axis=1,weights=a.ravel())
  x=int((12*(i%8)+x+.5)*1280/96);y=int((12*(i//8)+y+.5)*800/60)
  if 0<x<1280 and 0<y<761:
   candidates.extend([[k,x,y] for k in (1,2,3,4)])
 return [[0,0,0]]+candidates
def effector(a):
 k,x,y=map(int,a)
 return np.r_[np.eye(5)[k],x/1280,y/800]
class Retina:
 def __init__(self,seed):
  self.protos=np.random.default_rng(seed).uniform(0,1,(16,9));self.counts=np.zeros(16,int)
  self.last=np.zeros((5,9));self.loc=np.zeros((5,2));self.ids=np.arange(5);self.serial=5
  self.speed=np.zeros((5,2));self.occ=np.zeros(5,int);self.graph=np.zeros((5,5));self.active=np.zeros(5,bool)
  self.pairs=np.zeros((16,16));self.last_token=-1
 def see(self,pic,learn=True):
  f=fields(pic);d=((f[:,None]-self.protos)**2).mean(-1)
  match=d.argmin(1);err=d.min(1)
  if learn:
   for k in set(match):
    self.counts[k]+=1
    self.protos[k]+=(f[match==k].mean(0)-self.protos[k])/self.counts[k]**.6
  cells=np.argsort(-f.std(1),kind='stable')[:5]
  coords=np.array([cells%8/7,cells//8/4]).T
  self.active[:]=False
  for i,cell in enumerate(cells):
   if not f[cell].std():continue
   costs=((self.last-f[cell])**2).mean(-1)+((self.loc+self.speed-coords[i])**2).mean(-1)
   costs[self.active]=np.inf
   j=int(costs.argmin())
   if costs[j]>.16 or self.occ[j]>2:
    self.ids[j]=self.serial;self.serial+=1;self.speed[j]=0
   else:self.speed[j]=.5*(self.speed[j]+coords[i]-self.loc[j])
   self.active[j]=True;self.last[j]=f[cell];self.loc[j]=coords[i];self.occ[j]=0
  self.occ[~self.active]+=1
  self.graph=np.linalg.norm(self.loc[:,None]-self.loc,axis=-1)
  symbol=int(match[cells[0]])
  if self.last_token>=0 and learn:self.pairs[self.last_token,symbol]+=1
  self.last_token=symbol
  self.labels=match
  return np.bincount(match,minlength=16)/40,err,symbol
class Ridge:
 def __init__(self,n):
  self.cov=np.eye(n);self.weights=np.zeros((n,40))
 def predict(self,x):
  return research@example.invalid
 def update(self,x,y,rate=1.):
  v=self.cov@x;k=v/(1/rate+v@x)
  self.weights+=np.outer(k,y-self.predict(x));self.cov-=np.outer(k,v)
class Episodes:
 def __init__(self):
  self.keys=np.zeros((64,D));self.values=np.zeros((64,40));self.steps=np.zeros(64,int)
  self.n=0;self.access=np.zeros(64)
 def recall(self,key):
  n=min(self.n,64)
  if not n:return np.zeros(40),-1
  i=int((self.keys[:n]@unit(key)).argmax())
  return self.values[i],int(self.steps[i])
 def encode(self,key,value,t):
  i=self.n if self.n<64 else int(self.access.argmin())
  self.keys[i]=unit(key);self.values[i]=value;self.steps[i]=t
  self.access*=.97;self.access[i]=1;self.n+=1

