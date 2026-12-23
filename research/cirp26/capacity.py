"""Exploratory yoked stress test, not autonomous actions. Bounded 64-slot memory."""
from study import *
from register import verify
from statistics import mean
class Merge(Episodes):
 # Access supports retention; combine only near-duplicates under the current
 # within-bank nearest-neighbour distance for both key and reconstructed value.
 def recall(self,key):
  v,s=super().recall(key)
  if s>=0:self.last=s
  return v,s
 def encode(self,key,value,t):
  self.access[self.steps==getattr(self,'last',-1)]=1.
  k=unit(key);j=int((self.keys@k).argmax())
  d=1-self.keys@k;v=abs(self.values-value).mean(1)
  near=np.median(np.partition(1-self.keys@self.keys.T,1,axis=1)[:,1])
  typical=np.median(abs(self.values-np.median(self.values,axis=0)).mean(1))
  if d[j]<=near and v[j]<=typical:
   self.keys[j]=unit(self.keys[j]+k);self.values[j]=(self.values[j]+value)/2
   self.access*=.97;self.access[j]=1.;self.merged+=1;self.dest=j
  else:
   self.dest=int(self.access.argmin());super().encode(k,value,t)
def probe(b,examples):
 return [mae(trial(b,p,a)[0],tiles(q)) for p,a,q in examples]
def stream(seed,n):
 gen=np.random.default_rng(seed*37);g=Scene(seed,0)
 for t in range(n):
  pic=g.frame()/255.;o=targets(pic);a=o[gen.integers(len(o))]
  before=g.p.copy();q=g.step(a)/255.
  yield pic,a,q,float(np.linalg.norm(g.p-before))
def main():
 verify();dest=ROOT/'capacity';dest.mkdir(exist_ok=True)
 guard=(dest/'single.lock').open('a+b');msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 seal=dest/'protocol.json'
 if not seal.exists():write(seal,dict(time=time.time(),prior=sha(ROOT/'seal.json'),code=sha(Path(__file__)),seeds=list(range(88001,88033)),steps=128,
   scope='exploratory. imposed matched training transitions. No policy claims. Frozen learned comparator uses shadow updates discarded except dynamic variables. Old first 8 archived events, new eight separate domain-0 fixtures at 0/64/128. Preserve all raw inputs, states at boundaries, traces and scores.'))
 cfg=read(seal);assert sha(Path(__file__))==cfg['code']
 base,core,rows=parents();assert base.mem.n>=64
 old=[r[1:4] for r in rows[:8]];totals=[]
 for seed in cfg['seeds']:
  check()
  while (ROOT/'PAUSE').exists():check();time.sleep(1)
  record=dest/f'{seed}.json'
  if record.exists():
   v=read(record);assert sha(dest/v['path'])==v['sha'];totals.append(v['summary']);continue
  path=dest/f'{seed}-{time.time_ns()}.zip';summary={}
  examples=[r[:3] for r in stream(seed+800000,8)]
  history=list(stream(seed,cfg['steps']))
  with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
   f=io.BytesIO();np.savez(f,frames=np.stack([np.rint(p*255).astype('uint8') for p,a,q,d in history]+[np.rint(history[-1][2]*255).astype('uint8')]),actions=[a for p,a,q,d in history],costs=[d for p,a,q,d in history]);z.writestr('stimuli.npz',f.getvalue())
   for arm in ['freeze','fifo','access','merge']:
    b=copy.deepcopy(base);c=copy.deepcopy(core);run=[];result={};frozen=arm=='freeze'
    if arm=='merge':b.mem.__class__=Merge;b.mem.merged=0
    for t in range(129):
     if t in [0,64,128]:
      now=b.params();preds=[probe(b,old),probe(b,examples)]
      assert b.params()==now
      z.writestr(f'{arm}/{t}.json',encode(preds))
      if t:snapshot(z,arm+str(t),b,c)
      result.update({f'old{t}':mean(preds[0]),f'new{t}':mean(preds[1]),f'survivors{t}':int(np.isin(b.mem.steps,base.mem.steps).sum())})
     if t==128:break
     p,a,q,cost=history[t]
     if arm=='access':
      _,i=b.mem.recall(b.net.z[V]+b.net.z[R]+b.net.z[K]);b.mem.access[b.mem.steps==i]=1
     b.prepare(p,learn=not frozen);pred=b.predict(a)[0]
     row=dict(t=t,recall=b.retrieved,token=b.symbol,pred=pred,slots=b.mem.steps.copy(),wire_digest=digest([b.net.wire]),merged=getattr(b.mem,'merged',0),dest=getattr(b.mem,'dest',None))
     u=copy.deepcopy(b) if frozen else b;u.learn(a,q,1.,cost)
     if frozen:
      for name in ('pred','error','body','cost','effort','cycle'):setattr(b,name,getattr(u,name))
     corestep(c,b);row.update(after=b.params(),loss=mae(pred,tiles(q)),state=b.reg.project())
     run.append(row)
    if frozen:assert b.params()==base.params()
    result.update(merges=getattr(b.mem,'merged',0),recalls=len({r['recall'] for r in run}),mae=mean(r['loss'] for r in run))
    z.writestr(arm+'.json',encode(run));summary[arm]=result
  assert not blocked
  write(record,dict(path=path.name,sha=sha(path),summary=summary));totals.append(summary);print(seed,flush=True)
 write(dest/'summary.json',{a:{k:mean(x[a][k] for x in totals) for k in totals[0][a]} for a in totals[0]})
if __name__=='__main__':main()

