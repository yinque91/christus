from causalX import *
from routerXI import Router,choose,observe,alternative,risk
D11=root/'phaseXI';D11.mkdir(exist_ok=True)
arms=['full','native','passive','mean','frozen']
def replay(n,i,parent,d):
 p=starting(n,i,parent);b=p.bank
 m=initModels(load9(n)[0]['data'][i]['log'])[0];r=Router();trace=[]
 for ev in d['log'][i]:
  x,reg,base,y=map(np.array,[ev[k] for k in ('x','reg','pred','y')]);a=ev['a']
  z=m.predict(x,reg,base);assert np.allclose(z[0],ev['est'][0],atol=1e-12,rtol=0)
  u=r.input(x,reg,z[0]);q=b.infer(x,x[8:10]);assert np.allclose(base,q['pred'])
  l=risk(np.stack([base[a],alternative(b,x,x[8:10])[a],base[a]+z[1][a]]),y)
  trace.append([u,l]);r.update(u,l)
  b.revise(q,a,y);b.encode(x,x[8:10],a,y,'event')
  m.update(z,a,y,base,ev['gain'])
 p=reload9((X/f'{n}-{i}.zip').read_bytes(),parent)
 assert np.array_equal(p.bank.loss,b.loss) and p.c.step_index==5001
 saved=recover(d['snap'][-1][i][0],0);assert np.array_equal(m.w,saved.w)
 return p,saved,r,trace
def stimuli(s,N):
 g=np.random.default_rng([s,117]);start=g.integers(6,12);end=g.integers(22,30)
 order=g.permutation([1,2,3,4]);cells=[]
 for j in range(N):
  k=int(g.integers(4));w,pair=world(s,650+j,k)
  tag='stable'
  if start<=j<end:
   tag='changed';w.outcome[1:]=w.outcome[order]
  if j==3 or j==end+2:
   tag='outlier';w.outcome[1:]=w.outcome[[4,3,2,1]]
  frames=[w.apply(a) for a in range(5)]
  cells.append((pair,frames,tag))
 return cells
def play(p,m,r,cells,k,other):
 rows=[];prev=None
 for t,(pair,frames,tag) in enumerate(cells):
  o=p.observe(pair);d,z=choose(p,o,m,r,k);a=d['a']
  if k=='full':
   alt,_=choose(p,o,m,other,'full')
   d.update(alt=alt['a'],altK=alt['k'])
  # The unselected possible outcomes are read only by the evaluator after the choice.
  y=np.array([sight(f)[:2]-o[1][:2] for f in frames])
  pre=d['base'][a] if prev is None else prev.infer(o[1],o[2])['pred'][a]
  prev=copy.copy(p.bank);prev.loss=p.bank.loss.copy()
  for h in ['x','y','act','drift']:setattr(prev,h,getattr(p.bank,h).copy())
  d.update(x=o[1],reg=p.b.reg.project(),yAll=y,tag=tag,att=p.b.attention)
  observe(p,o,m,r,k,d,z,y[a])
  # Replace the two delayed targets by their actual observed values for the next step.
  delta=risk(pre,y[a])-d['loss'][0]
  gain=np.array([delta,float(np.mean((pre-y[a])**2)>np.mean((d['base'][a]-y[a])**2)+1e-12)])
  m.w[:,7:]+=np.outer(m.inv@z[2],gain);m.total[7:]+=gain
  actual=advance(p,o,a,frames[a],t);assert np.array_equal(actual,y[a])
  rows.append(d)
 return dict(rows=rows,router=vars(r),predictor=vars(m))
def experiment(n,s,parent,N=36,save=True):
 d=readX(X,n);trip=[replay(n,i,parent,d) for i in range(3)]
 cells=stimuli(s,N);values=[]
 for i,(p,m,r,trace) in enumerate(trip):
  result=dict(training=trace,initial=vars(r),arms={})
  for k in arms:
   copyP=copy.deepcopy(p)
   result['arms'][k]=play(copyP,copy.deepcopy(m),copy.deepcopy(r),cells,k,trip[(i+1)%3][2])
   if k=='full' and save:
    with (D11/f'{n}-{i}.zip').open('xb') as z:z.write(checkpoint(copyP))
  assert p.c.step_index==5001
  values.append(result)
 assert not blocked
 return dict(parent=n,seed=s,branches=values,llm=0)
def get11(n):
 idx=read(D11/f'{n}.json');assert idx['protocol']==sha(root/'PROTOCOL_XI.json')
 for k,v in idx['hash'].items():assert sha(D11/k)==v
 with gzip.open(D11/f'{n}.gz') as f:return json.load(f)
if __name__=='__main__':
 lock=(root/'XI.lock').open('a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 p=origin()
 if 'pilot' in sys.argv:
  now=time.time();v=experiment(161000,180001,p,6,False)
  put('pilotXI.json',dict(seconds=time.time()-now,bytes=len(encode(v)),sample=v['branches'][0]['arms']['full']['rows'][0]))
 else:
  cfg=read('PROTOCOL_XI.json')
  for k,h in cfg['hash'].items():assert sha(root/k)==h,k
  for n,s in zip(cfg['parents'],cfg['seeds']):
   check()
   while (root/'PAUSEXI').exists():check();time.sleep(2)
   if sum(f.stat().st_size for f in D11.iterdir())>420*1024**2:raise SystemExit('quota')
   if (D11/f'{n}.json').exists():get11(n);continue
   t=time.time()
   try:
    data=experiment(n,s,p)
    with gzip.open(D11/f'{n}.gz','xb',compresslevel=1) as f:f.write(encode(data))
    put(D11/f'{n}.json',dict(protocol=sha(root/'PROTOCOL_XI.json'),hash={k.name:sha(k) for k in D11.glob(f'{n}*')},seconds=time.time()-t,mem=mem()))
    print(n,round(time.time()-t,2),flush=True)
   except Exception:
    (D11/f'{n}.{time.time_ns()}.failure').write_text(traceback.format_exc());raise

