"""L2: exact double-buffer SM-CTRN equations with sparse per-organism recurrence."""
from base import *
class Core:
 def __init__(self,ids):
  d=heritage();self.n=len(ids);x=d['S'][ids]
  self.h=x[:,:200].copy();self.c=x[:,200:].copy();self.steps=d['T'][ids].copy()
  self.row,self.start=np.unique(np.where(d['mask'])[0],return_index=True)
  self.post,pre=np.where(d['mask']);assert len(self.row)==200
  self.pre=np.tile(pre.astype('int32'),(self.n,1))
  self.weights=np.tile(d['W'][d['mask']],(self.n,1))
  self.initial=self.weights[0].copy();self.pre0=pre.copy()
  for k in ['P','Q','U','tau','bc','b']:
   a=d[k].copy();a.flags.writeable=False;setattr(self,k,a)
  self.v=np.zeros_like(self.h);self.tick=0
  self.lastZ=np.zeros((self.n,69))
 def forward(self,z,cut=False):
  h=self.h;c=self.c
  out=np.empty_like(h)
  for a in range(0,self.n,32):
   sl=slice(a,a+32)
   x=np.take_along_axis(h[sl],self.pre[sl],axis=1)
   out[sl]=np.add.reduceat(x*self.weights[sl],self.start,axis=1)
  if cut:out.fill(0)
  self.v=out
  new=np.tanh(out+c@self.P.T+z@self.U.T+self.b)
  self.c=c+.05*(np.tanh(h@self.Q.T+self.bc)-c)
  self.h=h+(.1/self.tau)*(new-h)
  self.tick+=1;self.steps+=1
  if not np.isfinite(self.h).all() or np.abs(self.h).max()>4:raise ArithmeticError('core state')
  # Distributed fixed efferent wiring. No candidate labels or task score.
  return (self.h@self.U[:,::10])*6
if __name__=='__main__':
 c=Core([0,1]);r=template();d=heritage();r.load_state_arrays(d);r.h=c.h[0].copy();r.c=c.c[0].copy()
 g=np.random.default_rng(72);err=0
 for _ in range(128):
  x=g.uniform(-1,1,(2,69));r.step(x[0]);c.forward(x)
  err=max(err,abs(r.h-c.h[0]).max(),abs(r.c-c.c[0]).max())
 assert err<1e-12 and not np.shares_memory(c.weights[0],c.weights[1])
 dump(DATA/'stage4.json',dict(steps=128,maxDelta=err,edges=len(c.post)))
 print(err)
