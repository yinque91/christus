import experimentXII
from restXII import *
def run():
 events=[];samples=[]
 for n in read('PROTOCOL_XII.json')['parents']:
  d=get11(n)
  with gzip.open(DX/f'tempo-{n}.gz') as f:allruns=json.load(f)
  hold=load12('wake',n)
  for i,runs in enumerate(allruns):
   b=d['branches'][i];u,l=hist(b)
   for mode,trial in runs.items():
    q=Robust(u,l,restoreRouter(b['arms']['full']['router']))
    dtype=np.float32;q32=copy.deepcopy(q)
    for k,v in vars(q32).items():
     if isinstance(v,np.ndarray):setattr(q32,k,v.astype(dtype))
    count=0;prior=[];same=0
    for t,z in enumerate(trial['log']):
     q.x=np.array(z['cue']);v=q.tick()
     assert v['index']==z['index']
     q32.x=np.array(z['cue'],dtype)
     v32=q32.tick();same+=int(v32['index']==v['index'])
     if v['index']==-1:
      if not count:pause=v
      count+=1;continue
     if count:
      fixed=copy.deepcopy(q);fixed.W=v['pre'].copy();fixed.x=pause['cue'].copy()
      assert fixed.tick()['index']==-1
      assert np.array_equal(v['pre'],pause['pre'])
      def diff(x):
       return int(np.sum((x@v['pre']).argmin(1)!=(x@q.W).argmin(1)))
      x=np.array([a['u'] for a in hold['trials'][i]['probes']])
      events.append(dict(n=n,i=i,arm=mode,step=t,j=v['index'],same=v['index'] in prior,gap=count,gain=z['value'],weightChange=np.linalg.norm(q.W-v['pre']),history=diff(u),probes=diff(x),floatSame=v['index']==v32['index']))
     prior.append(v['index']);count=0
    assert np.allclose(q.W,trial['W'],atol=1e-11,rtol=0)
    samples.append([mode,same])
 for k in ('learned','perm'):
  v=[z for z in events if z['arm']==k]
  print(k,len(v),sum(w['gap']>=3 for w in v),sum(w['floatSame'] for w in v),sum(w['history']>0 for w in v),sum(w['probes']>0 for w in v),sum(z for a,z in samples if a==k))
 print(events[:1]);put('PAUSE_XII.json',dict(events=events,counts=samples))
if __name__=='__main__':run()

