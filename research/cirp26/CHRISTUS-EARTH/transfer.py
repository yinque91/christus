"""E006-010. Action loops generate observations. Plasticity interventions share the same sensory tape."""
from run8 import *
ARMS=['both','weight','structure','frozen','shuffle']
def groups(k):
 return [k*3,k*3+1,k*3+2,k*3]
def trial(k,folder):
 ids=groups(k);s=231700+k;folder.mkdir()
 bands=[];stats={}
 for j,length in enumerate((180,80,80,80,80)):
  h=Habitat(ids,s+100000*j,max(0,j-1),mirror=j==3)
  h.save(folder/f'begin{j}.npz')
  frames=[h.step() for _ in range(length)]
  store(folder/f'live{j}.npz',frames);h.save(folder/f'end{j}.npz')
  bands.append(np.stack([r['z'][:3,:52] for r in frames]))
  if j==0:
   c=h.d.core
   stats['twins']=int((c.pre[0]!=c.pre[3]).sum())
   stats['weightTwins']=np.linalg.norm(c.weights[0]-c.weights[3])
   stats['activity']=np.mean([np.linalg.norm(f['a']) for f in frames])
   stats['energy']=h.w.e[:4]
   stats['edits']=h.d.edits
 return bands,stats
def structural(c,prev,early):
 a=prev.copy();b=c.pre;orig=c.pre0
 # Compare unordered presynaptic neighbourhoods, not just occupied slots.
 def edge(x):return c.post[None,:]*200+x
 start=edge(orig[None])[0];added=[np.setdiff1d(x,start) for x in edge(a)]
 final=edge(b);net=[np.setdiff1d(x,start) for x in final]
 keep=[len(np.intersect1d(x,y)) for x,y in zip(added,net)]
 norm=np.linalg.norm
 w=c.weights-c.initial;old=early-c.initial
 return dict(added=[len(x) for x in added],net=[len(x) for x in net],kept=keep,
   slotCos=(w*old).sum(1)/np.maximum(1e-16,norm(w,axis=1)*norm(old,axis=1)),weightDelta=norm(w,axis=1))
def probe(ids,c,x):
 # Each environment starts with identical inherited fast states and empty transient buffer.
 d=Development(ids,20,'frozen');d.core.pre[:]=c.pre;d.core.weights[:]=c.weights
 H=[];A=[];Z=[]
 for frame in x:
  z=np.column_stack((frame,d.memory.access(frame)[0]));Z.append(z)
  A.append(d.core.forward(z));H.append(d.core.h)
 return np.stack(H),np.stack(A),np.stack(Z)
def fitScore(H,Y):
 def features(h):return np.column_stack([np.ones(len(h)),h])
 x=features(H[0][:-1]);coef=np.linalg.solve(x.T@x+np.eye(201)*.1,x.T@Y[0][1:])
 return [np.mean((features(h[:-1])@coef-y[1:])**2) for h,y in zip(H[1:],Y[1:])]
def paired(k,folder):
 bands,summary=trial(k,folder)
 ids=groups(k)[:3];output={};control=None
 for mode in ['frozen','weight','structure','both','shuffle']:
  h=Habitat(ids,231700+k,mode='both' if mode=='shuffle' else mode)
  d=h.d;c=d.core;edits=[];tape=bands[0]
  if mode=='shuffle':tape=tape[np.random.default_rng([231700+k,160]).permutation(len(tape))]
  raw=[];H=[];Z=[]
  for j,frame in enumerate(tape):
   act,ev=d.update(frame);edits.extend([[j,*e] for e in ev]);H.append(c.h);Z.append(c.lastZ);raw.append(act)
   if j==119:
    pre=c.pre.copy();early=c.weights.copy()
    h.save(folder/f'{mode}-120.npz')
  h.save(folder/f'{mode}-180.npz')
  struct=structural(c,pre,early)
  test=[probe(ids,c,b) for b in bands[1:]]
  features,voltage,inputs=map(np.stack,zip(*test))
  if mode=='frozen':control=voltage
  scores=[fitScore(features[:,:,i], [v[:,i] for v in bands[1:]]) for i in range(3)]
  with (folder/f'{mode}.npz').open('xb') as f:
   np.savez_compressed(f,raw=raw,H=H,Z=Z,edits=np.asarray(edits),testH=features,voltage=voltage,inputs=inputs)
  output[mode]=dict(**struct,score=scores,diff=np.mean((voltage-control)**2,axis=(0,1,3)),edits=d.edits)
 return dict(k=k,seed=231700+k,live=summary,arms=output)
if __name__=='__main__':
 lk=lock();assert read(DATA/'stage8.json')['steps']==1120
 freeze('protocol9');path=DATA/'paired';path.mkdir()
 for k in range(32):
  guard();r=paired(k,path/str(k));dump(path/f'{k}.json',r)
  print(k,usage(),flush=True)
