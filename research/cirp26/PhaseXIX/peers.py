from summary19 import *
def measure():
 rows=[]
 for k in range(32):
  d=path(k,k%8);u=k%3;peers=np.arange(3)!=u
  tmp=[]
  with np.load(d/'loss.npz') as z:
   for s in S:
    with np.load(d/f'{s}_192_log.npz') as f:
     measures=[]
     for key in ('h','a','z'):
      a=f[key][32:160];b=z[str(s)+key]
      if key=='a':a=a[:,:,:2];b=b[:,:,:2]
      def compare(q):
       selfDelta=q[u];peer=q[peers].mean()
       return [selfDelta,peer,selfDelta-peer]
      for start in (0,64):
       delta=(a-b)[start:start+64]
       measures.append(compare(np.sqrt(np.mean(delta**2,axis=(0,2)))))
     tmp.append(measures)
  rows.append(np.mean(tmp,axis=0))
 data=np.stack(rows)
 result={}
 for j,tag in enumerate(['stateLoss','stateRestore','motorLoss','motorRestore','inputLoss','inputRestore']):
  r=stats(data[:,j,2]);r.update(actor=data[:,j,0].mean(),peers=data[:,j,1].mean())
  print(tag,r['actor'],r['peers'],r['wins'])
  result[tag]=r
 return result
if __name__=='__main__':
 p=P/'peers.json';out=measure()
 if not p.exists():dump(p,out)
 else:assert read(p)==json.loads(json.dumps(out,default=lambda x:x.tolist()))
