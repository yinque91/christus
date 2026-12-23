from evaluate import *
def verify():
 assert seal()==read(P/'design.json')['files']
 test=read(P/'testfreeze.json');assert digest(P/'evaluate.py')==test['code'] and digest(P/'design.json')==test['design']
 checks=[];effects=[];errors=[]
 for k in range(32):
  d=R/f'probe{k:02}'
  while not (d/'score.npz').exists():
   if (P/'STOP').exists():raise InterruptedError
   time.sleep(3)
  with np.load(d/'bank.npz') as z:x=z['x'];v=z['v']
  # Independent trajectory check and scalar replay. No joint batching over arenas.
  for s in signs:
   p=folder(k,s)
   h=Life.restore(p/'state1536.npz');h.w.spin=0
   with np.load(p/'log1920.npz') as f:
    ref={key:f[key][:4] for key in ('a','body','h','z')}
    for j in range(4):
     obs=h.step()
     for key in ref:assert np.array_equal(obs[key],ref[key][j]),(k,key)
  with np.load(d/'score.npz') as z:
   for t in [1536,1920]:
    row=[]
    for si,s in enumerate(signs):
     w,e=resident(k,s,t)
     H=[]
     # Replay one individual per world, cycling across the three branches
     i=k%3
     for tape in x:
      c=Development([3*k+i],20,'frozen');c.core.weights[0]=w[i];c.core.pre[0]=e[i]
      hs=[]
      for r in tape:
       c.update(r[i:i+1]);hs.append(c.core.h[0])
      H.append(hs)
     X=np.concatenate((np.ones((8,95,1)),np.array(H)[:,1:]),axis=-1)
     y=v[:,1:,i]-v[:,:-1,i];A=X[:2].reshape(190,-1)
     dual=np.linalg.solve(A@A.T+np.eye(190)*.1,y[:2].reshape(190,2))
     error=np.mean((X[2:]@A.T@dual-y[2:])**2,axis=(1,2)).reshape(3,2)
     checks.append(abs(error-z[str(t)][si,i,0]).max())
    a=z[str(t)][:,:,0]
    row.append(float(np.mean([a[1,:,:,0]-a[0,:,:,0],a[0,:,:,1]-a[1,:,:,1]])))
    effects.append(row[0])
  if k%4==0:print(k,flush=True)
 assert max(checks)<1e-10
 result=dict(maxError=max(checks),n=len(checks),resume=64,delta=np.reshape(effects,(32,2)))
 dest=P/'verified.json'
 if not dest.exists():dump(dest,result)
 else:assert read(dest)==json.loads(json.dumps(result,default=lambda a:a.tolist()))
 print('PASS',max(checks))
if __name__=='__main__':verify()
