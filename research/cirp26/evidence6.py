"""Deterministic archival replay, no score selection or subject updates outside copied branch."""
from base6 import *
from perform4 import snapshot4,Library,array,variants,raw
from practice6 import Bench,incident,domains
import practice6 as impl
def capture(n,base,z,d):
 p,s=parent4(pairid(n),base);images=[]
 for j,r in enumerate(d['training']['events']):
  b=Bench(pairid(n),0,n*1000+j);pair=b.sample();obs=p.observe(pair);a=obs[5];assert a==r['action']
  post=b.apply(a);uid=f'{n}/learn/{j}';p.accept(obs,a,post,uid)
  assert p.b.params()==r['params']
  images.append(np.vstack((pair,post[None])))
 array(z,'practice',frames=images)
 snapshot4(z,'at_birth',p,s,Library())
 frames=[];rc=[];pairs=[]
 for r in d['agency']:
  pair,a,table,receipts=incident(n,r['j'],r['kind'],r['domain'])
  pairs.append(pair);frames.append(table);rc.append(receipts)
 array(z,'episodes',frames=frames,initial=pairs,receipt=rc)
 for i,name in enumerate(domains):
  seen=[];sensor=impl.sense;readout=impl.sight
  def keep(x):seen.append(x[0]);return sensor(x)
  def after(x):seen.append(x[None]);return readout(x)
  impl.sense=keep;impl.sight=after
  try:x,b,y=impl.samples(n,i,160 if i==10 else 64)
  finally:impl.sense=sensor;impl.sight=readout
  if i!=10:assert np.allclose(y,d['transfer'][name]['truth'])
  array(z,name,pixels=np.concatenate(seen,axis=0))
 center=131008+n%32
 for a,stage,split in [('learn',[(0,'AB',2)],400000),('held',[(1,'ABC',1),(2,'ABC',1),(3,'ABC',1)],500000)]:
  raw(z,a,variants(pairid(n),stage,center+split))
if __name__=='__main__':
 guard=lock6();cfg=verify('PROTOCOL_VI.json');base=parents()
 for n in cfg['seeds']:
  safe();path=root/f'raw6/pixels-{n}.zip'
  if path.is_file():
   with zipfile.ZipFile(path) as z:assert z.testzip() is None and 'held/oracle.json' in z.namelist()
   continue
  with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:capture(n,base,z,get('main',n))
  print(n,path.stat().st_size,flush=True)
 assert not blocked

