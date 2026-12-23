from run8 import *
def single():
 h=Habitat([0],233001);f=DATA/'alone';f.mkdir();execute(h,f,1120,chunk=80)
 return dict(change=np.linalg.norm(h.d.core.weights-h.d.core.initial),edits=h.d.edits,energy=h.w.e[0],x=h.w.x[0])
def intervention():
 src=DATA/'colony'/'state-224.npz';d=DATA/'fork';d.mkdir();scores={};ref=None
 for mode in ('both','noAudio','noBody','cut','noMemory'):
  h=Habitat.restore(src);h.d.mode=mode
  if mode=='noMemory':
   from plasticity import Trace
   h.d.memory=Trace(128,0)
  f=[h.step() for _ in range(32)]
  store(d/f'{mode}.npz',f);h.save(d/f'{mode}-end.npz')
  x=np.stack([r['a'] for r in f]);wr=h.d.core.weights
  if ref is None:ref=x;W=wr
  scores[mode]=dict(motion=np.mean((x[:,:,:2]-ref[:,:,:2])**2),body=np.mean(h.w.e[:128]),weight=np.linalg.norm(W-wr),sounds=np.mean(abs(np.stack([r['z'][:,40:42] for r in f]))))
 with np.load(DATA/'colony/log-224.npz') as z:assert np.array_equal(ref,z['a'])
 return scores
def memory():
 with np.load(DATA/'colony/log-0.npz') as f:tape=f['z'][:,:16,:52]
 scores={}
 for capacity in [20,4,0]:
  h=Habitat(list(range(16)),231600,capacity=capacity);d=h.d
  a=[];err=[];z=[]
  for frame in tape:
   a.append(d.update(frame)[0]);err.append(d.readerr);z.append(d.core.lastZ)
  if capacity==20:ref=np.stack(a)
  with (DATA/f'mem{capacity}.npz').open('xb') as f:np.savez_compressed(f,a=a,err=err,z=z)
  scores[capacity]=[np.mean(err),np.mean((ref-a)**2)]
 return scores
if __name__=='__main__':
 lk=lock();guard()
 dump(DATA/'aux9.json',dict(single=single(),fork=intervention(),memory=memory()))
