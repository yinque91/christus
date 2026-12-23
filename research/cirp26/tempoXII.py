"""Post-hoc temporal diagnostic; no test data received in the quiet phase."""
import experimentXII
from restXII import *
def extrapolate(u,l,r,shuffle=None):
 q=Robust(u,l,r)
 Z=q.Z
 x=np.concatenate([Z[:-3],Z[1:-2],Z[2:-1]],axis=1)
 y=Z[3:] if shuffle is None else Z[3:][shuffle]
 # Same ridge as XI. No random or external input at inference.
 W=np.linalg.solve(x.T@x+3*np.eye(x.shape[1]),x.T@y)
 state=Z[-3:].ravel();logs=[]
 for t in range(64):
  q.x=q.center+q.scale*state[-24:]
  rec=q.tick()
  h=state@W
  logs.append(dict(index=rec['index'],cue=rec['cue'],value=max(rec['g']),next=h))
  state=np.r_[state[24:],h]
 return dict(log=logs,W=q.W,transition=W)
def diagnostic(n):
 data=load12('quiet',n);d=get11(n);samples=[]
 for i,v in enumerate(data['rows']):
  u,l=hist(d['branches'][i]);r=restoreRouter(d['branches'][i]['arms']['full']['router'])
  a=extrapolate(u,l,r)
  g=np.random.default_rng([n,i,214])
  b=extrapolate(u,l,r,g.permutation(len(u)-3))
  samples.append(dict(learned=a,perm=b))
 return samples
def temporal_summary(log):
 ix=[v['index'] for v in log];u=np.array([v['cue'] for v in log])
 return dict(steps=sum(i>=0 for i in ix),resume=int(any(x<0 and y>=0 for x,y in zip(ix,ix[1:]))),ended=int(ix[-1]<0),drift=np.linalg.norm(u[-1]-u[-2]),firstDrift=np.linalg.norm(u[1]-u[0]),last16=sum(x>=0 for x in ix[-16:]))
def test(n,s,p):
 d=get11(n)
 with gzip.open(DX/f'tempo-{n}.gz') as f:sample=json.load(f)
 q=load12('quiet',n);metrics=[];raw=[]
 for i,v in enumerate(sample):
  a,m,r=restored(n,i,p,d)
  targets=dict(learned=np.array(v['learned']['W']),perm=np.array(v['perm']['W']),wait=r.W,original=np.array(q['rows'][i]['runs']['conservative']['W'][-1]))
  h=[]
  for j in range(12):
   w,pair=world(s,900+j,j%4);o=a.observe(pair,True)
   z=m.predict(o[1],o[0].reg.project(),o[4]['pred'])
   u=r.input(o[1],o[0].reg.project(),z[0])
   methods={k:int(np.argmin(u@val)) for k,val in targets.items()}
   preds=np.stack([o[4]['pred'],alternative(a.bank,o[1],o[2]),o[4]['pred']+z[1]])
   outcomes=np.stack([sight(w.apply(action))[:2]-o[1][:2] for action in range(5)])
   errors=risk(preds,outcomes).mean(1)
   h.append(dict(u=u,methods=methods,risk=errors))
  raw.append(h)
  metrics.append(dict(**{k:temporal_summary(v[k]['log']) for k in v},original=temporal_summary(q['rows'][i]['runs']['conservative']['logs']),errors={k:np.mean([a['risk'][a['methods'][k]] for a in h]) for k in targets}))
 return raw,metrics
if __name__=='__main__':
 if 'freeze' in sys.argv:
  put('tempo_protocolXII.json',dict(code=sha(root/'tempoXII.py'),seeds=list(range(192100,192132)),design='Post hoc only. 64 internal steps using ridge temporal propagation from previous three internal vectors. Permuted successor control. Report quiet transitions and fresh matched risk; no selection or primary substitution.'))
 else:
  cfg=read('tempo_protocolXII.json');assert cfg['code']==sha(root/'tempoXII.py')
  parents0=read('PROTOCOL_XII.json')['parents']
  if 'quiet' in sys.argv:
   for n in parents0:
    guard12();s=diagnostic(n)
    with gzip.open(DX/f'tempo-{n}.gz','xb',compresslevel=1) as f:f.write(encode(s))
  else:
   p=origin();rows=[];raw=[]
   for n,s in zip(parents0,cfg['seeds']):
    guard12();u,m=test(n,s,p);raw.append(u);rows.append(m)
   with gzip.open('tempo_probes.gz','xb') as f:f.write(encode(raw))
   put('TEMPO_XII.json',dict(rows=rows,summary=reduce11([reduce11(m,np.mean) for m in rows],stats)))

