"""Read-only prior lineage, mutable in-process reconstruction in the new directory."""
from run3 import *
from clone4 import *
from verify11 import load as restore_np
def past(n,what):
 f,h=read4(ROOT/'inheritance4.json')['sources'][str(n)][what];path=P3/what/f
 assert sha4(path)==h
 return zipfile.ZipFile(path)
def parent4(n,base):
 p=recover3(n,base)
 with past(n,'formal3') as z:
  p.b,p.c=restore_np(z,'S/A/end','',*base)
  with np.load(BytesIO(z.read('S/A/trace.npz')),allow_pickle=False) as t:
   s=Search(p,'A',np.zeros((4,10)))
   for k in ['terms','templates','ns','hit','total','cut','old']:
    if k in t:s.__dict__[k]=t[k]
   s.mass=t['last'];s.key=int(t['key']);s.offset=int(t['offset'])
   s.events=json.loads(z.read('S/A/history.json'))
   for j,(a,y) in enumerate(s.events):
    v=t['pred'][j,int(t['chosen'][j])//5,a]
    s.n[a]+=1;s.sum[a]+=t['residual'][j];s.err[a]+=np.linalg.norm(v-t['residual'][j])
  assert p.c.step_index==4613 and len(s.events)==16
 return p,s
def audit():
 from agency3 import attribution
 rows=[];base=parents()
 for seed in read(ROOT/'design3.json')['seeds']:
  p,s=parent4(seed,base)
  with past(seed,'agency3') as z:cases=json.loads(z.read('agency.json'))
  for a,b in zip(cases[::5],cases[1::5]):
   assert all(a[k]==b[k] for k in ('pair','post','issued','prior','score'))
   assert (a['active'],b['active'])==(1,0)
   motion=sense(np.array([a['pair']],dtype=np.uint8))[0,8:10]
   score=attribution(motion,np.array(a['observed']),np.array(a['prior']))
   assert abs(score-a['score'])<1.e-10
   rows.append(dict(seed=seed,trial=a['trial'],issued=a['issued'],same=True,confidence=score,external_wrong=bool(score>.5)))
 assert not blocked
 write4(ROOT/'twins4.json',dict(n=len(rows),errors=sum(r['external_wrong'] for r in rows),rows=rows))
 print(len(rows),sum(r['external_wrong'] for r in rows))
if __name__=='__main__':audit()

