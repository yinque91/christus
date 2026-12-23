"""Separate conformance checks; v1 failures stay visible in check2.txt."""
from legacy import *
from retrieval import Current
from statistics import mean
def verify_all():
 verify();confirm()
 archived=read(ROOT/'parent.json')
 assert all(sha(P/k)==v for k,v in archived['hashes'].items())
 print('Original hashes',len(archived['hashes']))
 saved=parents();seeds=read(ROOT/'protocol.json')['seeds'];assert len(set(seeds))==32
 joint=[];legacy=[];changed=0
 for seed in seeds:
  v=read(ROOT/'legacy'/f'{seed}.json');p=ROOT/'legacy'/v['file'];assert sha(p)==v['sha']
  legacy.append(v['known'])
  r=read(ROOT/'formal'/f'{seed}.json');assert r['llm']==0 and sha(ROOT/'formal'/r['file'])==r['sha256']
  with zipfile.ZipFile(ROOT/'formal'/r['file']) as z:
   s=json.loads(z.read('summary.json'));changed+=int([x['action'] for x in s['D']['events']]!=v['actions'])
   assert all(x['options']==17 for arm in s.values() for x in arm['events'])
   for j in range(8):
    row=lambda k,phase:json.loads(z.read(f'{seed}/{k}/{j}.{phase}.json'))
    h=row('A','before')
    for k in 'BEJT':
     b=row(k,'before');assert h['frame']==b['frame'] and h['options']==b['options'] and h['chosen']==b['chosen']
     assert row(k,'after')['frame']==row('A','after')['frame']
  b,c,r,g=reopen(seed,'A',4,saved)
  with zipfile.ZipFile(ROOT/'formal'/read(ROOT/'formal'/f'{seed}.json')['file']) as z:
   exp=json.loads(z.read(f'{seed}/A/4.before.json'))
   pic=g.frame()/255.;b.prepare(pic);d=r.choose(b,pic,targets(pic))
   equal(b.net.wire,exp['wire']);equal(d['scores'],exp['policy']['scores']);assert d['index']==exp['chosen']
 print('32/32 checkpoint reload, raw frames, effector choices and numeric scores verified')
 print('Legacy MAE',mean(legacy),'D trajectory differences',changed)
 for seed in read(ROOT/'capacity/protocol.json')['seeds']:
  for sub in ('capacity','cue'):
   row=read(ROOT/sub/f'{seed}.json')
   assert sha(ROOT/sub/row.get('path',row.get('checkpoint')))==row['sha']
 x=copy.deepcopy(saved[0]);x.__class__=Current
 for p in saved[2][0:3]:
  _,_,m=trial(x,p[1],p[2]);assert 'recall' not in vars(m.mem)
 print('Capacity and cue hash checks 64/64, frozen cue 3/3')
 assert not blocked
 print('Numerical probes have no blocked calls.')
if __name__=='__main__':verify_all()

