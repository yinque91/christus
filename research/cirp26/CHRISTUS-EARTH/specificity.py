"""Exploratory test: re-use identical inherited individuals on another actual sensory tape."""
from innovation import *
from assessment import summary
if __name__=='__main__':
 lk=lock();p=DATA/'specificity';p.mkdir()
 dump(p/'plan.json',dict(code=digest(__file__),protocol='Exploratory matched training history swap k -> k+16 mod 32 within slot; same starting h,c and target domain bands. MSE foreign minus own. 16 pair clusters. No retuning.'))
 diffs=[]
 for k in range(32):
  guard();j=(k+16)%32;ids=groups(k)[:3];d=Innovation(ids)
  with np.load(DATA/'confirm'/str(j)/'world0.npz') as f:
   for x in f['z'][:,:3,:52]:d.update(x)
  dest=DATA/'confirm'/str(k);bands=[]
  for i in range(1,5):
   with np.load(dest/f'world{i}.npz') as f:bands.append(f['z'][:,:3,:52])
  H=np.stack([probe(ids,d.core,b)[0] for b in bands])
  scores=[fitScore(H[:,:,i],[b[:,i] for b in bands]) for i in range(3)]
  own=read(dest/'paired.json')['innovation']['loss'];diffs.append(float(np.mean(scores)-np.mean(own)))
  with (p/f'{k}.npz').open('xb') as f:np.savez_compressed(f,H=H,W=d.core.weights,pre=d.core.pre,foreign=scores,own=own)
 r=dict(deltas=diffs,clusters=summary(np.mean(np.reshape(diffs,(2,16)),axis=0)));dump(p/'results.json',r);print(r['clusters'])
