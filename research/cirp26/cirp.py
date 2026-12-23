"""CIRP/1. No words on the wire. Sparse numeric type IDs and ordered timestamps."""
import numpy as np
from dataclasses import dataclass
V,H,B,A,R,M,W,C,L,K=range(10)
D=12
# Undirected topology, distinct learned matrices and precision in each direction.
EDGES=[(V,A),(V,M),(V,W),(V,R),(V,C),(H,W),(H,C),(H,R),(B,A),(B,R),(B,W),
       (A,W),(A,M),(R,M),(R,W),(M,C),(M,W),(C,L),(M,L),(C,W)]+[(K,i) for i in range(K)]
MASK=np.zeros((10,10),bool)
for i,j in EDGES:MASK[i,j]=MASK[j,i]=True
def pad(x,n=40):
 a=np.asarray(x,float).ravel()
 if not np.isfinite(a).all():raise ValueError('nonfinite')
 out=np.zeros(n);out[:min(n,len(a))]=a[:n];return out
def unit(x):return x/max(1e-12,np.linalg.norm(x))
@dataclass
class Packet:
 tick:int
 source:int
 target:int
 tag:int
 variance:float
 body:np.ndarray
 generation:int=0
 def encode(self):
  a=np.asarray(self.body,dtype='<f8')
  if a.ndim>3 or a.size>4096 or not np.isfinite(a).all() or not 0<=self.variance:raise ValueError('shape/range')
  header=np.array([1,self.tick,self.source,self.target,self.tag,self.variance,self.generation,a.ndim,*a.shape],'<f8')
  return header.tobytes()+a.tobytes()
 @staticmethod
 def decode(buf):
  a=np.frombuffer(buf,dtype='<f8')
  if len(a)<8 or a[0]!=1 or not np.isfinite(a).all():raise ValueError('version')
  n=int(a[7])
  if n not in range(4):raise ValueError('dimensions')
  return Packet(*map(int,a[1:5]),float(a[5]),a[8+n:].reshape(tuple(map(int,a[8:8+n]))),int(a[6]))
class Net:
 def __init__(self,seed,mode='learn'):
  rng=np.random.default_rng(seed);self.mode=mode;self.seed=seed;self.t=0
  self.z=np.zeros((10,D));self.enc=rng.normal(0,.18,(10,D,40))
  self.edge=rng.normal(0,.18,(10,10,D,D))*MASK[:,:,None,None]
  self.err=np.ones((10,10));self.count=np.zeros(10,int);self.wire=np.zeros((10,10,D))
  self.slow=self.z.copy();self.history=np.zeros((3,10,D));self.rates=np.linspace(.12,.85,10)
 def event(self,drive,off=(),learn=True):
  # Double buffer. Latent state at t can influence other populations only at t+1.
  ids=sorted(set(drive)-set(off))
  live=np.isin(np.arange(10),ids);allow=MASK&live[:,None]&live[None,:]
  x=np.zeros((10,40))
  for i in ids:x[i]=pad(drive[i])
  prev=self.z.copy();prev[~live]=0
  raw=np.tanh(np.einsum('ijk,ik->ij',self.enc,x))
  msg=np.einsum('stij,sj->sti',self.edge,prev)
  if self.mode=='random':msg=np.random.default_rng(self.seed+self.t).normal(0,.2,msg.shape)
  if self.mode=='silent':msg.fill(0)
  msg[~allow]=0
  precision=allow/(.01+self.err)
  self.att=precision/np.maximum(1.e-12,precision.sum(0))
  self.wire=msg
  incoming=(msg*self.att[:,:,None]).sum(0)
  rate=self.rates[:,None]
  nxt=np.tanh(raw+incoming+.2*self.slow)
  self.z[live]=(prev*rate+nxt*(1-rate))[live]
  self.z[list(off)]=0
  if learn:
   delta=raw[None,:,:]-msg
   if self.mode=='learn':
    scale=.18*allow/(1+(prev**2).sum(1)[:,None])
    self.edge+=scale[:,:,None,None]*delta[:,:,:,None]*prev[:,None,None,:]
    self.err[allow]+=.1*((delta**2).mean(-1)-self.err)[allow]
   # Locally adapted lossy encoder with tied decoder.
   residual=x-np.einsum('ijk,ij->ik',self.enc,raw)
   self.enc[live]+=(.035*raw[:,:,None]*residual[:,None,:]/(1+(raw**2).sum(1)[:,None,None]))[live]
   self.slow[live]+=.025*(self.z-self.slow)[live];self.count[live]+=1
  self.history=np.roll(self.history,1,axis=0);self.history[0]=self.z;self.t+=1
  return self.z
 def packets(self):
  return [Packet(self.t,int(i),int(j),0,float(self.err[i,j]),self.wire[i,j],int(self.count[i]))
          for i,j in zip(*np.where(self.att>0))]

