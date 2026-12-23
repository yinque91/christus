from base7 import *
from study import snapshot
from formation import extract,menu
from init6 import put
from math import comb
out=root/'ix'
out.mkdir(exist_ok=True)
def origin():
 p=restore7(0,parents())
 assert p.c.step_index==4709 and len(p.bank.ids)==144
 return p
def checkpoint(p):
 f=io.BytesIO()
 with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  snapshot(z,'p',p.b,p.c);z.writestr('bank',encode(vars(p.bank)))
 return f.getvalue()
def reload9(data,p):
 with zipfile.ZipFile(io.BytesIO(data)) as z:
  b,c=rebuild(z,'p','',p.b,p.c,[])
  q=Probe(b,c,'A')
  for k,v in json.loads(z.read('bank')).items():
   setattr(q.bank,k,[np.array(t) for t in v] if k in ('x','y','drift') else np.array(v) if k in ('loss','cut','active') else v)
 return q
def scene(n,t,i=None,dom=0):
 w=Bench(pairid(0),dom,n*1000+t);pair=w.sample()
 if i is not None:
  # random signed transformations drawn independently for each history
  g=np.random.default_rng([n,i,134])
  effect=w.truth['effects'][g.permutation([1,2,3,4])]
  scale=g.uniform(.5,1.5)
  w.outcome[1:]=w.truth['p']+w.truth['free']+np.rint(scale*effect)
 return w,pair
def record(p,n,t,i):
 w,pair=scene(n,t,i if t<36 else None)
 o=p.observe(pair);a=o[5];b=p.b;d=o[4]
 r=dict(t=t,a=a,x=o[1],pred=d['pred'],score=d['score'],support=o[6],reg=b.reg.project(),attention=b.attention,recall=b.retrieved,core=b.core,weight=d['weight'],z=b.net.z[R].copy())
 y,_,_=p.accept(o,a,w.apply(a),str(n)+'/'+str(t))
 r.update(y=y,err=np.mean((y-d['pred'][a])**2),post=b.reg.project(),worldError=np.mean(b.error**2))
 return r
def panel(n):
 for j in range(12):
  w,pair=scene(n,300+j,None,1 if j>=6 else 0)
  yield pair,np.array([sight(w.apply(a))[:2]-sight(pair[1])[:2] for a in range(5)])
def probe9(p,cases):
 r=[]
 for pair,y in cases:
  b,x,v,opts,h,a,s=p.observe(pair,True)
  r.append(dict(a=a,y=y,pred=h['pred'],score=h['score'],att=b.attention,recall=b.retrieved,support=s,reg=b.reg.project()))
 return r
def trial(n,parent,save=True):
 cases=list(panel(n));data=[];clones=[copy.deepcopy(parent) for _ in range(3)]
 assert not np.shares_memory(clones[0].bank.loss,clones[1].bank.loss)
 for i,p in enumerate(clones):
  log=[];probes=[]
  for j in range(108):
   log.append(record(p,n,j,i))
   if j in (35,59,107):
    probes.append(probe9(p,cases))
    if j==35:
     snap=checkpoint(p);q=reload9(snap,parent)
     assert encode(probes[-1])==encode(probe9(q,cases))
     p=q;clones[i]=p
  data.append(dict(log=log,probes=probes))
  if save:
   for k,s in [('36',snap),('108',checkpoint(p))]:
    with (out/f'{n}-{i}-{k}.zip').open('xb') as f:f.write(s)
 twin=copy.deepcopy(parent)
 assert encode([record(twin,n,j,0) for j in range(36)])==encode(data[0]['log'][:36])
 for i,p in enumerate(clones):
  donor=clones[(i+1)%3];cuts={}
  for arm in ['reg','bank','loss']:
   q=copy.deepcopy(p)
   if arm=='reg':
    for k in ('fast','mid','long','pending','innovation'):setattr(q.b.reg,k,copy.deepcopy(getattr(donor.b.reg,k)))
    q.b.net.z[R]=donor.b.net.z[R]
   if arm=='bank':q.bank=copy.deepcopy(donor.bank)
   if arm=='loss':q.bank.loss=donor.bank.loss.copy()
   cuts[arm]=probe9(q,cases)
  data[i]['cuts']=cuts
 assert not blocked and parent.c.step_index==4709
 return dict(n=n,data=data,llm=len(blocked),sham=True)
def vec(r,key):return np.array([x[key] for x in r])
def summary(d):
 u=d['data'];res={};P=[[r['probes'][j] for r in u] for j in range(3)]
 def profile(rs,key):
  a=np.array([vec(r,key) for r in rs])
  return np.eye(5)[a] if key=='a' else a
 for k in ['a','pred','reg','score','att']:
  xs=[profile(v,k) for v in P]
  for j,x in enumerate(xs):
   diff=x-np.roll(x,1,0)
   res[k+str(j)]=float(np.mean(diff**2))*(2.5 if k=='a' else 1)
  for label,sl in [('seen',slice(0,6)),('novel',slice(6,12))]:
   a,b=[v[:,sl] for v in (xs[0],xs[2])]
   res[k+label]=float(np.mean((a-a.mean(0))*(b-b.mean(0))))
  for arm in ('reg','bank','loss'):
   alt=profile([r['cuts'][arm] for r in u],k)
   res[arm+'_'+k]=float(np.mean((alt-xs[-1])**2))*(2.5 if k=='a' else 1)
 for j,rs in enumerate(P):
  err=profile(rs,'pred')-profile(rs,'y')
  res['loss'+str(j)]=np.mean(err**2)
  res['bias'+str(j)]=np.mean(err.mean(axis=1)**2)
 res['recovery']=res['loss0']-res['loss2']
 res['update']=np.mean([np.mean(np.abs(vec(r['log'],'weight')[-1]-vec(r['log'],'weight')[35])) for r in u])
 return res
if __name__=='__main__':
 guard=(root/'ix.lock').open('a+b');msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
 p=origin()
 if 'pilot' in sys.argv:
  d=trial(160001,p,False)
  put('pilot9.json',dict(metrics=summary(d),time=time.time()));print(summary(d));sys.exit()
 cfg=read('protocol9.json')
 for path,h in cfg['hash'].items():assert sha(root/path)==h,path
 for n in cfg['seeds']:
  check()
  while (root/'PAUSE9').exists():
   check();time.sleep(2)
  if sum(f.stat().st_size for f in out.iterdir())>420*1024**2:raise SystemExit('quota')
  idx=out/f'{n}.json'
  if idx.exists():
   for k,h in read(idx)['files'].items():assert sha(out/k)==h
   continue
  start=time.time()
  try:
   d=trial(n,p)
   with gzip.open(out/f'{n}.gz','xb',compresslevel=1) as f:f.write(encode(d))
   put(idx,dict(files={f.name:sha(f) for f in out.glob(f'{n}*')},metrics=summary(d),seconds=time.time()-start,mem=mem(),protocol=sha(root/'protocol9.json')))
   print(n,round(time.time()-start,2),flush=True)
  except Exception:
   (out/f'{n}.failure').write_text(traceback.format_exc());raise

