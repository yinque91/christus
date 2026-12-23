from core13 import *
from collections import Counter
modes='A B C D E F G H I J recent freq error randomPause outside noQ noReturn core off legacy noise decay'.split()
def active(e):return e[0] not in ('PAUSE','REST')
def mem(e):return e[0] in ('RECALL','REEVALUATE')
def resumes(a):
 z=[active(e) for e in a];return [i for i in range(1,len(z)) if z[i] and not z[i-1]]
def legacy(data,N,mode):
 p,m,r,u,l,H,A=data
 obj=Robust(u,l,r) if mode=='H' else Recall(u,l,r)
 events=[]
 for t in range(N):
  rec=obj.tick();j=rec['index'];name='REEVALUATE' if j>=0 else 'PAUSE'
  events.append([name,j,None,name,j,float(np.max(rec['g'])),float(np.linalg.norm(obj.W-rec['pre']))])
 c=p.c
 return dict(events=events,requests=[],W=obj.W,step=c.step_index,trace=obj.x,query=None,drive=None,faults=c.faults),np.tile(np.r_[c.h,c.c],(N+1,1))
def maskFor(mode,N,ref,g):
 if mode not in ('J','randomPause','outside'):return None
 n=sum(map(active,ref))
 if mode=='J':return np.diff(np.arange(N+1)*n//N)>0
 if mode=='outside':return np.arange(N)<n
 return g.permutation(np.arange(N)<n)
def trial(data,port,donor,mode,N,seed,ref):
 if mode in ('legacy','H'):return legacy(data,N,mode)
 rng=np.random.default_rng(seed)
 if mode=='F':port=Port(data,rng.permutation(len(data[3])))
 mask=maskFor(mode,N,ref,rng)
 return roll(data,port,N,mode,seed,donor,mask)
def coreGuard():
 check()
 while (root/'PAUSE13').exists():check();time.sleep(2)
 if sum(p.stat().st_size for p in Z13.iterdir())>850*1024**2:raise SystemExit('trace quota')
def case(s,i,j):return [int(s),int(i),int(j),13]
def save13(key,n,record,paths):
 dest=Z13/f'{key}-{n}.gz'
 assert not blocked
 with gzip.open(dest,'xb',compresslevel=1) as f:f.write(encode(record))
 put(dest.with_suffix('.json'),dict(files={p.name:sha(p) for p in paths+[dest]},protocol=sha(root/'PROTOCOL_XIII.json'),llm=len(blocked),memory=globals()['resource_mem'](),time=time.time()))
from reserve11 import mem as resource_mem
def load13(key,n):
 f=Z13/f'{key}-{n}.gz';z=read(f.with_suffix('.json'))
 assert z['protocol']==sha(root/'PROTOCOL_XIII.json') and not z['llm']
 for k,h in z['files'].items():assert sha(Z13/k)==h
 with gzip.open(f) as b:return json.load(b)
def startup():
 lock=(root/'phase13.lock').open('a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 cfg=read('PROTOCOL_XIII.json')
 for f,h in cfg['code'].items():assert sha(root/f)==h,f
 return lock,cfg,origin()
def snap(q,d,ht):
 p=copy.deepcopy(q);p.c.h=ht[:200].copy();p.c.c=ht[200:].copy();p.c.step_index=int(d['step']);p.b.core=codes(p.c);return p
def block(n,s,parent,N):
 pop=subject(n,parent);records=[];paths=[]
 for i,data in enumerate(pop):
  port=Port(data);results={};arr={};ref=[]
  assert port.h.shape==(244,8)
  for j,k in enumerate(modes):
   r,h=trial(data,port,pop[(i+1)%3][0].c,k,N,case(s,i,j),ref)
   assert np.isfinite(h).all() and r['faults']==data[0].c.faults
   if k=='A':ref=r['events']
   arr[k]=h.astype('float32');arr[k+'_terminal']=h[-1]
   results[k]=r
  file=Z13/f'track-{n}-{i}.npz'
  with file.open('xb') as f:np.savez_compressed(f,**arr)
  paths.append(file)
  q=snap(data[0],results['A'],arr['A_terminal'])
  p=Z13/f'rest-{n}-{i}.zip'
  with p.open('xb') as f:f.write(checkpoint(q))
  paths.append(p);records.append(results)
 save13('rest',n,dict(n=n,s=s,logs=records),paths)
if __name__=='__main__':
 if 'smoke' in sys.argv:
  p=origin();pop=subject(161000,p);rows=[];t=time.time()
  for i,data in enumerate(pop):
   port=Port(data);rr={};ref=[]
   for j,k in enumerate(modes):
    r,h=trial(data,port,pop[(i+1)%3][0].c,k,128,case(200000,i,j),ref)
    if k=='A':ref=r['events']
    rr[k]=dict(ops=Counter(z[0] for z in r['events']),resume=resumes(r['events']),delta=np.linalg.norm(h[-1]-h[0]),faults=r['faults'])
   rows.append(rr)
  put('pilot13.json',dict(rows=rows,seconds=time.time()-t));print(time.time()-t)
 else:
  lock,cfg,parent=startup()
  for n,s in zip(cfg['parents'],cfg['seeds']):
   coreGuard()
   if (Z13/f'rest-{n}.json').exists():load13('rest',n);continue
   t=time.time()
   try:block(n,s,parent,cfg['slots'])
   except Exception:
    (Z13/f'{n}.failure').write_text(traceback.format_exc());raise
   print(n,round(time.time()-t,2),flush=True)


