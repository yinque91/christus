"""Research excerpt. Requires the original Development superclass and NumPy."""
import numpy as np
from transfer import Development

class Innovation(Development):
 def update(self,x):
  c=self.core;rec,self.readerr=self.memory.access(x);z=np.column_stack([x,rec]);c.lastZ=z
  h=c.h;voltage=c.forward(z);self.last=c.h-h
  # Afferent surprise is the change relative to the cell's own slow current.
  self.mean+=.025*(h-self.mean)
  a=(h-self.mean);pre=self.fast.copy();self.fast+=.24*(a-self.fast)
  recurrent=c.v;local=(c.h-h)*c.tau/.1
  # Decorrelate predictable change, leaving input residuals in the fast state.
  self.previous=x;events=[]
  for u in range(c.n):
   idx=c.pre[u];w=c.weights[u];base=c.initial
   front=pre[u,idx];post=local[u,c.post]
   factor=1+np.add.reduceat(front**2,c.start)
   delta=-.085*front*post/factor[c.post]-.001*(w-base)
   self.slow[u]+=.06*(delta-self.slow[u])
   dw=.55*delta+.45*self.slow[u]
   w+=dw;self.Wdelta[u]=np.linalg.norm(dw)
   norm=np.sqrt(np.add.reduceat(w*w,c.start));parentnorm=np.sqrt(np.add.reduceat(base*base,c.start))
   w*=np.minimum(1,parentnorm/np.maximum(norm,1e-12))[c.post]
   dest=int(np.argmax(abs(local[u])))
   lo=c.start[dest];hi=c.start[dest+1] if dest<199 else len(idx)
   strength=abs(pre[u]*local[u,dest]);strength[idx[lo:hi]]=-1;strength[dest]=-1
   src=int(strength.argmax());j=lo+int(np.argmin(abs(w[lo:hi])+abs(self.slow[u,lo:hi])))
   before=float(w[j]);bound=abs(before)+abs(self.slow[u,j])
   if strength[src]>bound:
    prev=int(idx[j]);idx[j]=src;w[j]=-np.copysign(abs(before),pre[u,src]*local[u,dest])
    self.edits[u]+=1;self.slow[u,j]=0
    events.append((u,dest,int(j),prev,src,before,float(w[j]),float(strength[src]),float(bound)))
  return voltage,events
