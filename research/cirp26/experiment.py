from study import *
from formation import Probe, sight
from world2 import Bench
from metrics2 import metrics,aggregate
from inherit import hashfile
import gc

def store(z,name,value):
 data=encode(value);z.writestr(name+'.json',data)
def snap(z,path,p):
 snapshot(z,path,p.b,p.c);store(z,path+'.bank',vars(p.bank))
def oldscore(b,old):
 return [mae(trial(b,p,a)[0],tiles(q)) for _,p,a,q,_ in old[:8]]
def exams(z,p,seed,t,cfg,idx):
 # 0 = same-family holdout, 1..3 held-out environment structures.
 result=[];sets=[];idxes=[];saved=p.b.params()
 for kind in range(4):
  bench=Bench(seed,kind,400);samples=[]
  for j in range(cfg['probes']):
   pair=bench.sample()
   b,x,v,opts,h,i,_=p.observe(pair,True)
   # Nuisance-only matched intervention. No effects or feedback passed to the model.
   twin=pair.copy()
   for l in range(2):
    m=np.median(pair[l]);twin[l][pair[l]==m]=50-m
   _,alt,_,_,counter,_,_=p.observe(twin,True)
   predictions={p.arm:(h['pred'],counter['pred'])}
   if p.arm=='A':
    null=np.zeros((5,2))
    labels=np.array(p.bank.act);responses=np.array(p.bank.y)
    simple=np.stack([responses[labels==k].mean(0) if k in labels else responses.mean(0) for k in range(5)])
    predictions.update(H=(null,null),I=(simple,simple))
    for label,kw in [('no_credit',dict(reset=True)),('no_archive',dict(trim=True)),('crosswire',dict(shuffle=True))]:
     other=p.bank.infer(x,v,**kw)
     other2=p.bank.infer(alt,v,**kw)
     predictions[label]=(other['pred'],other2['pred'])
     idxes.append([kind,j,label,int(np.lexsort((b.select(opts)[1],other['score']))[-1])!=i])
   sets.append((kind,j,predictions))
   if p.arm=='A':samples.append(dict(frames=pair,truth=bench.truth,after=np.stack([bench.apply(m) for m in range(5)])))
  if p.arm=='A' and t==cfg['at'][0]:store(z,'probes/'+str(kind),samples)
 # Evaluate only after predictions have been fixed. No return channel to the policy.
 store(z,f'{p.arm}/exam{t}',dict(records=sets,choice_cuts=idxes))
 for kind in range(4):
  bench=Bench(seed,kind,400)
  by={}
  for k,j,preds in sets:
   if k!=kind:continue
   bench.sample()
   for name,(main,twin) in preds.items():
    by.setdefault(name,[]).append(metrics(main,bench.truth['free'],bench.truth['effects'],twin))
  result.append({name:aggregate(a) for name,a in by.items()})
 assert saved==p.b.params()
 return result
def seedrun(z,seed,cfg,state):
 b,c,old=state;summary={};ref=[];common=None
 for arm in cfg['arms']:
  p=Probe(b,c,arm);bench=Bench(seed,0,50);rng=np.random.default_rng([seed,8173]);times=0.
  first=p.b.params();results={};stats=[];steps=cfg['steps']
  if arm=='A':snap(z,'base',p)
  for t in range(steps):
   frames=bench.sample();start=time.process_time();before=p.b.params()
   o=p.observe(frames);model,x,v,opts,h,i,support=o
   chosen=i if arm=='A' else int(rng.integers(5)) if arm=='C' else ref[t]
   if arm=='A':ref.append(i)
   stable=p.bank.infer(x,v,reset=True)
   pick0=int(np.lexsort((support,stable['score']))[-1])
   uid=f'{arm}/{t}'
   times+=time.process_time()-start
   # The rationales below are numeric evidence, never human-readable reasoning.
   store(z,uid+'.pre',dict(history=p.bank.ids,pair=frames,params=before,cut=p.bank.cut,
    feature=x,motion=v,options=opts,proposed=i,chosen=chosen,control=pick0,latent=model.net.z,
    wire=model.net.wire,attention=model.attention,retrieval=model.retrieved,prior=model.reg.project(),
    support=support,hypotheses=h,LLM=len(blocked)))
   frame=bench.apply(chosen);start=time.process_time()
   y,errors,observed=p.accept(o,chosen,frame,uid);times+=time.process_time()-start
   if arm=='D':assert p.b.params()==first
   top=np.unravel_index(h['weight'].argmax(),h['weight'].shape)
   bad=bool(errors[top]>np.sum(h['weight']*errors))
   store(z,uid+'.post',dict(y=y,frame=frame,credit=observed,actual=bench.truth,errors=errors,loss=p.bank.loss,
       core=p.c.h,core_c=p.c.c,reg=p.b.reg.project(),params=p.b.params(),counterexample=bad))
   stats.append([chosen,i,pick0,bad,top[0],top[1],float(np.linalg.norm(y-h['pred'][observed]))])
   if t+1 in cfg['at']:
    snap(z,f'{arm}/ck{t+1}',p)
    results[str(t+1)]=dict(domains=exams(z,p,seed,t+1,cfg,0),old=oldscore(p.b,old))
  summary[arm]=dict(results=results,training=stats,cpu=times,stored=len(p.bank.ids),initial=first)
 assert not blocked and len({s['initial'] for s in summary.values()})==1
 store(z,'results',summary)
def run(smoke):
 assert __debug__
 root=ROOT/('pilot2' if smoke else 'paired2');root.mkdir(exist_ok=True)
 lockfile=(ROOT/'pair2.lock').open('a+b');msvcrt.locking(lockfile.fileno(),msvcrt.LK_NBLCK,1)
 assert ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 if smoke:cfg=dict(seeds=[121],steps=13,at=[12,13],arms='ABCDEFG',probes=1)
 else:
  from freeze2 import verify
  verify();cfg=read(ROOT/'design2.json')
 state=parents()
 for seed in cfg['seeds']:
  check()
  while (ROOT/'PAUSE2').exists():check();time.sleep(1)
  if (ROOT/'STOP2').exists():return
  if sum(p.stat().st_size for p in root.iterdir())>1100*1024**2:raise SystemExit('size guard')
  done=root/f'{seed}.json'
  if done.exists():
   r=read(done);assert hashfile(root/r['file'])==r['sha'] and r['seal']==hashfile(ROOT/'seal2.json');continue
  name=root/f'{seed}-{time.time_ns()}.zip';start=time.time()
  try:
   with zipfile.ZipFile(name,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:seedrun(z,seed,cfg,state)
   write(done,dict(seed=seed,started=start,seconds=time.time()-start,sha=hashfile(name),file=name.name,bytes=name.stat().st_size,resources=mem(),llm=len(blocked),seal=None if smoke else hashfile(ROOT/'seal2.json')))
   print(seed,name.stat().st_size,round(time.time()-start,2),flush=True);gc.collect()
  except Exception:
   name.with_suffix('.failure').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':run('--smoke' in sys.argv)

