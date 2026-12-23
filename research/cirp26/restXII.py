from naturalXII import Recall,rest
from experimentXII import *
class Robust(Recall):
 def offers(self,local=True):
  d,_,weights,x=super().offers(local)
  v=[]
  for block in np.array_split(np.arange(len(d)),2):
   w=weights[block];w=w/w.sum()
   k=self.K[block];c=k.T@(w[:,None]*d[block]);q=(k*k).T@w
   v.append((2*np.sum(c*d,axis=1)-q*np.sum(d*d,axis=1))/3)
  return d,np.minimum(*v),weights,x
def autonomous(u,l,r,N,cls=Recall,x=None,local=True):
 q=cls(u,l,r)
 if x is not None:q.x=x.copy()
 logs=[];states=[q.W.copy()]
 for _ in range(N):
  logs.append(q.tick(local));states.append(q.W.copy())
 return states,logs,q.x
def quiet(n,p,N):
 d=get11(n);allrows=[]
 for i,b in enumerate(d['branches']):
  u,l=hist(b);a,m,r=restored(n,i,p,d)
  assert r.n==len(u)==220
  assert np.allclose(r.W,r.P@u.T@l,atol=1e-11)
  before=(a.b.params(),a.c.step_index,len(a.bank.ids),m.n)
  # No stimulus, action, labels or random number generator enter these runs.
  orig=r.W.copy()
  v=autonomous(u,l,r,N)
  robust=autonomous(u,l,r,N,Robust)
  pool=autonomous(u,l,r,N,local=False)
  peer=hist(d['branches'][(i+1)%3])[0][-1]
  swap=autonomous(u,l,r,N,x=peer)
  big=silent(u,l,r,N)
  # The evaluator produces matched controls separately after all autonomous offers.
  g=np.random.default_rng([n,i,1212]);order=g.permutation(len(u))
  shuffled=autonomous(u[order],l[order],r,N,x=u[-1])
  random=rest(u,l,r,N,schedule=[int(g.integers(len(u))) if e['index']>=0 else -1 for e in v[1]])
  control=rest(u,l,r,N,schedule=[-1]*N)
  assert before==(a.b.params(),a.c.step_index,len(a.bank.ids),m.n) and np.array_equal(r.W,orig)
  runs=dict(active=v,conservative=robust,globalMean=pool,swap=swap,projection=big,shuffled=shuffled,random=random,wait=control)
  summary={k:summarize(q) for k,q in runs.items()}
  packed={}
  for k,(ws,seq,cue) in runs.items():
   packed[k]=dict(W=ws,ix=[e['index'] for e in seq],end=cue)
   if k in ('active','conservative'):packed[k]['logs']=seq
  allrows.append(dict(u=u,l=l,summary=summary,runs=packed,permutation=order,pre=before))
 return dict(n=n,rows=allrows,llm=len(blocked))
def save12(key,n,obj,files=[]):
 assert not blocked
 dest=DX/f'{key}-{n}.gz'
 with gzip.open(dest,'xb',compresslevel=1) as f:f.write(encode(obj))
 put(dest.with_suffix('.json'),dict(hash={a.name:sha(a) for a in [dest,*files]},protocol=sha(root/'PROTOCOL_XII.json'),llm=0,time=time.time(),mem=mem()))
def load12(key,n):
 path=DX/f'{key}-{n}.gz';v=read(path.with_suffix('.json'))
 assert not v['llm'] and v['protocol']==sha(root/'PROTOCOL_XII.json')
 for f,h in v['hash'].items():assert sha(DX/f)==h
 with gzip.open(path) as f:return json.load(f)
def guard12():
 check()
 while (root/'PAUSEXII').exists():check();time.sleep(2)
 if sum(f.stat().st_size for f in DX.iterdir())>450*1024**2:raise SystemExit('quota')
def begin12():
 g=(root/'XII.lock').open('a+b');msvcrt.locking(g.fileno(),msvcrt.LK_NBLCK,1)
 c=read('PROTOCOL_XII.json')
 for f,h in c['code'].items():assert sha(root/f)==h,f
 return g,c,origin()
if __name__=='__main__':
 lock,c,p=begin12()
 for n in c['parents']:
  guard12()
  if (DX/f'quiet-{n}.json').exists():load12('quiet',n);continue
  save12('quiet',n,quiet(n,p,c['budget']));print(n,flush=True)

