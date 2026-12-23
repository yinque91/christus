"""Additional exact CIRP10 arm. Keeps its stored audio during training only.
Evaluation on common masked sensors like the original formal protocol."""
from verify11 import *
class Exact(Lab):
 def prepare(self,pic,learn=True,**kw):
  if learn:return Cortex.prepare(self,pic)
  return super().prepare(pic,learn=False,**kw)
def confirm():
 verify()
 saved=parents();base,core,rows=saved
 for mode in ('muted','exact'):
  x=copy.deepcopy(base);x.__class__=Cortex;y=copy.deepcopy(base)
  if mode=='muted':x.audio.fill(0);x.net.z[H].fill(0)
  else:y.__class__=Exact
  pic=Scene(54,0).frame()/255.;x.prepare(pic);y.prepare(pic,lag=True)
  equal(x.select(targets(pic))[1],y.select(targets(pic))[1])
  print(mode,'PASS')
def supplement():
 verify();target=ROOT/'legacy';target.mkdir(exist_ok=True)
 f=(target/'single.lock').open('a+b');msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
 protocol=read(ROOT/'protocol.json')
 if not (target/'frozen.json').exists():
  write(target/'frozen.json',dict(registered=time.time(),prior=sha(ROOT/'seal.json'),script=sha(Path(__file__)),metric='descriptive only, original CIRP10 prepare/select + shared frozen battery, no replacement of D',seeds=protocol['seeds']))
 assert read(target/'frozen.json')['script']==sha(Path(__file__))
 base,core,rows=parents()
 for seed in protocol['seeds']:
  check()
  while (ROOT/'PAUSE').exists():check();time.sleep(1)
  out=target/f'{seed}.json'
  if out.exists():assert sha(target/read(out)['file'])==read(out)['sha'];continue
  b=copy.deepcopy(base);b.__class__=Exact;c=copy.deepcopy(core);g=Scene(seed,0)
  archive=target/f'{seed}-{time.time_ns()}.zip';trace=[]
  with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
   snapshot(z,'D0',b,c)
   for j in range(8):
    frame=g.frame();pic=frame/255.;opts=targets(pic);p=g.p.copy()
    b.prepare(pic);ix,scores,preds=b.select(opts)
    z.writestr(f'{j}.before.json',encode(dict(frame=frame,options=opts,ix=ix,scores=scores,preds=preds,retrieved=b.retrieved,wire=b.net.wire,reg=b.reg.project(),llm=len(blocked))))
    q=g.step(opts[ix]);b.learn(opts[ix],q/255.,1.,float(np.linalg.norm(g.p-p)));corestep(c,b)
    snapshot(z,'D'+str(j+1),b,c)
    z.writestr(f'{j}.after.json',encode(dict(frame=q,params=b.params())))
    trace.append(opts[ix])
   tests=battery(b,seed,rows);z.writestr('battery.json',encode(tests))
  assert not blocked
  write(out,dict(file=archive.name,sha=sha(archive),known=float(np.mean([x['known'] for x in tests if x['domain']>0])),actions=trace))
if __name__=='__main__':
 confirm()
 if '--run' in sys.argv:supplement()

