from life import *
signs=(-1,1)
times=(384,1536,1920)
def resident(k,s,t):
 with np.load(folder(k,s)/f'state{t}.npz') as z:return z['core.weights'],z['core.pre']
def arena(k,j,s):
 return Life(groups(k)[:3],2401700+k+10000*j,j-1,mode='frozen',mirror=j==3,spin=s)
def save(p,**kw):
 tmp=p.with_suffix('.tmp'+str(time.time_ns()))
 with tmp.open('xb') as f:np.savez_compressed(f,**kw)
 tmp.rename(p)
def bank(k,d):
 p=d/'bank.npz'
 if not p.exists():
  obs=[];vel=[];act=[]
  for j in range(1,5):
   for s in signs:
    h=arena(k,j,s);frames=[h.step() for _ in range(96)]
    obs.append([f['z'][:,:52] for f in frames]);vel.append([f['body'][:3,2:4] for f in frames]);act.append([f['a'] for f in frames])
  save(p,x=obs,v=vel,a=act)
 with np.load(p) as z:return z['x'],z['v']
def assess(k,x,v,w,e):
 # Vectorise independent resets across eight tapes. Each row keeps its own memory.
 d=Development(groups(k)[:3]*8,20,'frozen');c=d.core
 c.weights[:]=np.tile(w,(8,1));c.pre[:]=np.tile(e,(8,1))
 H=[]
 for a in x.transpose(1,0,2,3):
  b=a.reshape(24,52);c.forward(np.column_stack((b,d.memory.access(b)[0])));H.append(c.h.reshape(8,3,200))
 H=np.stack(H,axis=1);out=[]
 for i in range(3):
  X=np.concatenate([np.ones((8,96,1)),H[:,:,i]],axis=2)
  res=[]
  for xx,y in [(X[:,1:],np.diff(v[:,:,i],axis=1)),(X[:,:-1],x[:,1:,i])]:
   U=xx[:2].reshape(-1,201);Y=y[:2].reshape(-1,y.shape[-1])
   coef=np.linalg.solve(U.T@U+.1*np.eye(201),U.T@Y)
   res.append(np.mean((xx[2:]@coef-y[2:])**2,axis=(1,2)).reshape(3,2))
  out.append(res)
 return np.array(out)
def closed(k,d,trained):
 p=d/'behavior.npz'
 if p.exists():return
 bodies=[];actions=[]
 for w,e in trained:
  for j in (2,3,4):
   for s in signs:
    h=arena(k,j,s);c=h.d.core;c.weights[:]=w;c.pre[:]=e
    f=[h.step() for _ in range(64)]
    assert np.array_equal(w,c.weights) and np.array_equal(e,c.pre)
    bodies.append([r['body'][:3] for r in f]);actions.append([r['a'] for r in f])
 save(p,b=np.reshape(bodies,(2,3,2,64,3,8)),a=np.reshape(actions,(2,3,2,64,3,7)))
def evaluate(k):
 guard();d=R/f'probe{k:02}';d.mkdir(exist_ok=True)
 if (d/'score.npz').exists():return
 x,v=bank(k,d)
 c=Development(groups(k)[:3]).core;w0=c.weights;e0=c.pre
 out={'baseline':assess(k,x,v,w0,e0)}
 for t in times:
  trained=[resident(k,s,t) for s in signs]
  out[str(t)]=[assess(k,x,v,w,e) for w,e in trained]
  if t>384:
   out[f'weight{t}']=[assess(k,x,v,w,e0) for w,e in trained]
   out[f'edge{t}']=[assess(k,x,v,w0,e) for w,e in trained]
 closed(k,d,trained)
 save(d/'score.npz',**out)
 print(k,flush=True)
def swap(k):
 d=R/f'probe{k:02}';p=d/'other.npz'
 if p.exists():return
 x,v=bank(k,d);r={}
 for s in signs:
  obj=Innovation(groups(k)[:3]);c=obj.core
  for t in range(384,1921,384):
   with np.load(folder((k+16)%32,s)/f'log{t}.npz') as f:frames=f['z'][:,:,:52]
   for obs in frames:obj.update(obs)
   if t>=1536:
    r[f'w{s}_{t}']=c.weights.copy();r[f'e{s}_{t}']=c.pre.copy()
    r[f'y{s}_{t}']=assess(k,x,v,c.weights,c.pre)
 save(p,**r);print('swap',k,flush=True)
if __name__=='__main__':
 if 'seal' in sys.argv:dump(P/'testfreeze.json',dict(time=time.time(),code=digest(__file__),design=digest(P/'design.json')))
 else:
  f=read(P/'testfreeze.json');assert digest(__file__)==f['code'] and digest(P/'design.json')==f['design'] and seal()==read(P/'design.json')['files']
  a=sys.argv[1];assert a in ['evaluate','swap'];lk=lease(a)
  for k in range(32):
   while not all((folder(k if a=='evaluate' else (k+16)%32,s)/'state1920.npz').exists() for s in signs) or (a=='swap' and not (R/f'probe{k:02}'/'score.npz').exists()):
    if (P/'STOP').exists():raise InterruptedError
    time.sleep(2)
   guard()
   if (P/'STOP').exists():raise InterruptedError
   (evaluate if a=='evaluate' else swap)(k)
