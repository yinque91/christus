"""New appearance-only intervention. Freeze before generation; do not adapt any model."""
from base6 import *
from analyze6 import stats,compare
from practice6 import Bench,draw,sight,sense,row
from units6 import Graph
import sys
name='appearance_protocol6.json'
def test(n):
 z=get('main',n)['training']['graph']
 m=Graph.__new__(Graph);m.__dict__.update(z);m.mu=np.array(m.mu);m.scale=np.array(m.scale)
 g=np.random.default_rng([n,99637]);rows=[];pixels=[];last=0
 for j in range(48):
  b=Bench(pairid(n),0,n*40000+2400+j);pair=b.sample();a=int(g.integers(1,5))
  shape,r,t,bg=b.args;v=b.truth['v'];c=b.truth['p'];dest=b.outcome[a]
  frames=[];xs=[];ys=[]
  for tone in [t,t+(82 if t<180 else -82)]:
   u=np.stack([draw(point,shape,r,tone,bg) for point in [c-v,c,dest]])
   x=sense(u[None,:2])[0];xs.append(row(x,a,last));ys.append(sight(u[2])[:2]-x[:2]);frames.append(u)
  assert np.allclose(ys[0],ys[1]);pixels.append(frames)
  rows.append(dict(a=a,x=xs,y=ys,full=m.predict(np.array(xs)),removed=m.predict(np.array(xs),'removed')))
  last=a
 return rows,np.array(pixels)
if 'freeze' in sys.argv:
 freeze(['brightness6.py','units6.py','practice6.py','PROTOCOL_VI.json'],name,dict(seeds=verify('PROTOCOL_VI.json')['seeds'],scope='Follow-up after observing 40 surviving nodes. New 48 nonzero action scenes each; paired only tone change +-82 with identical dynamics, free displacement, shape and target. Frozen full versus deletion. Descriptive seed t interval on MSE change, also report selected subgroup.'))
else:
 guard=lock6();out=[]
 groups=read('STRUCTURE_FORMATION_VI.json')['confirmation']
 for n,h in zip(verify(name)['seeds'],groups):
  safe()
  if not (root/f'raw6/appearance-{n}.idx').exists():
   r,px=test(n)
   with (root/f'raw6/appearance-{n}.npz').open('xb') as f:np.savez_compressed(f,frames=px)
   archive('appearance',n,r)
  r=get('appearance',n);y=np.array([a['y'] for a in r])
  row0=dict(n=n,selected=h['passed']>0)
  for a in ['full','removed']:
   p=np.array([u[a] for u in r]);err=np.mean((p-y)**2,(0,2));row0[a]=dict(base=err[0],tone=err[1],increase=err[1]-err[0],shift=np.mean(np.linalg.norm(p[:,1]-p[:,0],axis=1)))
  out.append(row0)
 results={g:stats([{k:r[k] for k in ['full','removed']} for r in out if g=='all' or r['selected']]) for g in ['all','selected']}
 # interval halfwidth for the selected subgroup df 9, not df 31
 for a in results['selected'].values():
  for h in a.values():h['ci95']=[h['mean']+(x-h['mean'])*2.2622/2.04 for x in h['ci95']]
 print(results);put('APPEARANCE_VI.json',dict(summary=results,rows=out))

