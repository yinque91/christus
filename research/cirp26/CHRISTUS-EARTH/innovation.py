"""Separate prospective check: synaptic adaptation to local lagged innovations.
No change to the sealed main comparison. Competition is intermittent by evidence only."""
from transfer import *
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
def run():
 lk=lock();p=DATA/'innovation';p.mkdir()
 dump(p/'protocol.json',dict(code=digest(__file__),time=time.time(),design='post hoc mechanism, fresh 32 matched four-body worlds, decorrelating local changes vs frozen; unchanged transfer score and evaluation, no retuning',seeds=list(range(271700,271732))))
 for k in range(32):
  guard();ids=groups(k)[:3];s=271700+k;folder=p/str(k);folder.mkdir();bands=[]
  for j,N in enumerate([180,80,80,80,80]):
   h=Habitat(groups(k),s+100000*j,max(0,j-1),'frozen',mirror=j==3)
   frames=[h.step() for _ in range(N)];store(folder/f'world{j}.npz',frames)
   bands.append(np.array([f['z'][:3,:52] for f in frames]))
  scores={}
  for name in ['frozen','innovation']:
   d=Innovation(ids) if name=='innovation' else Development(ids,mode='frozen')
   c=d.core;evs=[];outputs=[];states=[]
   for t,x in enumerate(bands[0]):
    a,ev=d.update(x);outputs.append(a);states.append(c.h);evs.extend([[t,*r] for r in ev])
    if t==119:pre=c.pre.copy();early=c.weights.copy()
   features,volts,inputs=map(np.stack,zip(*[probe(ids,c,b) for b in bands[1:]]))
   loss=[fitScore(features[:,:,i],[b[:,i] for b in bands[1:]]) for i in range(3)]
   scores[name]=dict(**structural(c,pre,early),loss=loss)
   with (folder/f'{name}.npz').open('xb') as file:np.savez_compressed(file,events=evs,H=states,a=outputs,W=c.weights,pre=c.pre,begin=pre,early=early,testH=features,testA=volts)
  dump(folder/'paired.json',scores);print(k,flush=True)
 h=Habitat(list(range(16)),238833);h.d.__class__=Innovation
 execute(h,p/'live',1120,chunk=80)
 dump(p/'summary.json',dict(sat=np.mean(abs(h.d.core.h)>.95),energy=h.w.e[:16].mean(),edits=h.d.edits))
if __name__=='__main__':run()
