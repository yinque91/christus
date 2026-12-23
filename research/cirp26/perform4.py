from restore4 import *
from methods4 import Library,plan,senses,outputs
from agency3 import attribution
from laboratory4 import build
from collections import Counter
DEST=Path('RESEARCH_ROOT/CHRISTUS_AMD01_20261221_evidence')
def guard4(d):
 if shutil.disk_usage(d).free<7*1024**3 or min(mem())<900*1024**2:raise SystemExit('resource guard')
def gate4(d):
 guard4(d)
 while (ROOT/'PAUSE4').exists():
  if (ROOT/'STOP4').exists():raise SystemExit('stop')
  time.sleep(1);check()
 if (ROOT/'STOP4').exists():raise SystemExit('stop')
 if sum(f.stat().st_size for f in d.iterdir())>1250*1024**2:raise SystemExit('cap')
def variants(seed,stages,split):
 q=[]
 for l,kinds,n in stages:
  for j in range(n):
   for k in kinds:
    for role in (0,1):q.append((l,k,j,role))
 rng=np.random.default_rng([seed,split,183]);rng.shuffle(q)
 return [build(seed,k,l,j,role,split)+(dict(kind=k,role=role,layout=l,trial=j),) for l,k,j,role in q]
def render_features(row):
 from methods4 import sense
 frames,cue,motor,phase=row[0]
 return sense(frames),sense(cue),sight(row[1][0])[:2]
def raw(z,label,events):
 array(z,label+'/raw',images=[v[0][0] for v in events],extra=[v[0][1] for v in events],cmd=[v[0][2] for v in events],
       phase=[v[0][3] for v in events],outcomes=[v[1] for v in events])
 store(z,label+'/oracle',[dict(**v[3],latent=v[2]) for v in events])
def one(p,s,lib,arm,preview,observe,training,cut=''):
 frames,cues,cmd,phase=preview
 b=p.b;inp,x=senses(preview,s,b,cut)
 # No candidate sees the future. Past trial zero is an archived observation.
 y0=sight(observe(0))[:2]-x[0,:2]
 actual={0:y0}
 old=s.view(x)[4:];expected=old[-1][0,cmd[0]]-old[-1][0,0]
 prior=attribution(x[0,8:],y0,expected)
 # The original III attribution was computed from the inherited induction bank.
 if arm=='I':
  o=p.observe(frames[0],True);q=o[4]['pred']
  prior=attribution(o[2],y0,q[cmd[0]]-q[0])
 pool=list(range(1,len(cmd)));history=[];evidence=[];pre=b.params()
 # Additional self-selected probes are budgeted equally across arms.
 for j in range(3):
  d=plan(lib.bank,inp,actual,arm,b,pool)
  choice=d['proposal']
  if arm=='I' and pool:
   # Legacy choice logic on the available sensory/motor menu.
   scores=s.select(x,np.ones((len(cmd),5)),0,project(b,x))['scores']
   choice=int(pool[np.argmax(scores[pool,cmd[pool]])])
  if arm in ('H','I'):d['posterior']=prior
  evidence.append(dict(p=d['posterior'],raw=d['raw'],separation=d['separation'],support=d['support'],failure=d['failure'],w=d['weights'],value=d['spread'],pred=d['output'],dependent=d['dependent']))
  if j==2:break
  pool.remove(choice)
  frame=observe(choice)
  y=sight(frame)[:2]-x[choice,:2]
  actual[choice]=y
  history.append([choice,int(cmd[choice]),int(phase[choice]),y.tolist()])
  if training:
   lib.history.append((inp[choice],y))  # H: discarded shadow computation
   if arm=='I':p.accept(p.observe(frames[choice]),int(cmd[choice]),frame,'practice')
   else:apply3(p,s,frames[choice],x[choice],int(cmd[choice]),frame)
 if not training:assert pre==b.params()
 return dict(steps=history,evidence=evidence,prior=prior,inputs=inp,y0=y0,params=[pre,b.params()],llm=len(blocked))
def snapshot4(z,label,p,s,lib):
 snapshot(z,label,p.b,p.c)
 store(z,label+'.state',dict(search=vars(s),methods=lib.bank,history=lib.history,version=lib.version,
    old_induction=vars(p.bank)))
def run_one(z,seed,base,cfg,smoke):
 train=variants(seed,[(0,'ABC',cfg['rounds'])],cfg['training'])
 tests=variants(seed,cfg['test'],cfg['held']) if not smoke else train[:4]
 raw(z,'learn',train);raw(z,'novel',tests)
 old=base[0].b;stamp=old.params()
 for arm in cfg['arms']:
  p,s=copy.deepcopy(base);lib=Library()
  if arm=='H':s.arm='H'
  if arm=='G':p.b.off=(M,)
  rng=np.random.default_rng([seed,3319])
  path='arms/'+arm;start=time.process_time();learned=[];wires=[];cores=[]
  for j,row in enumerate(train):
   trial=one(p,s,lib,arm,row[0],lambda i:row[1][i],True)
   learned.append(trial);wires.append(p.b.net.wire.copy());cores.append(p.c.h.copy())
   if (j+1)%cfg['block']==0:
    if arm=='E':lib.bank=list(range(10));lib.develop(arm,rng)
    else:lib.develop(arm,rng)
    if arm=='A':snapshot4(z,path+f'/cycle{j+1}',p,s,lib)
  trainingtime=time.process_time()-start
  if arm=='H':assert p.b.params()==stamp
  store(z,path+'/discovery',lib.revisions);store(z,path+'/train',learned)
  array(z,path+'/internal',wire=wires,core=cores)
  if arm!='A':snapshot4(z,path+'/end',p,s,lib)
  if arm=='E':lib.bank=list(range(10))
  evaluate=[]
  start=time.process_time()
  for row in tests:
   evaluate.append(one(p,s,lib,arm,row[0],lambda i:row[1][i],False))
  testtime=time.process_time()-start
  store(z,path+'/test',evaluate)
  store(z,path+'/final',dict(bank=lib.bank,version=lib.version,training=trainingtime,evaluation=testtime))
 assert base[0].b.params()==stamp and not blocked
def main(pilot):
 dest=DEST/('pilot4' if pilot else 'formal4');dest.mkdir(exist_ok=True)
 g=(ROOT/'guard4.lock').open('a+b');msvcrt.locking(g.fileno(),msvcrt.LK_NBLCK,1)
 assert ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 if pilot:cfg=dict(training=414,held=0,seeds=[96021],arms='ABCDEFGHI',rounds=2,block=6)
 else:
  from register4 import verify4
  verify4();cfg=read4(ROOT/'protocol4.json')
 state=parents()
 for n in cfg['seeds']:
  gate4(dest);end=dest/f'{n}.json'
  if end.exists():
   d=read4(end);assert sha4(dest/d['file'])==d['sha'] and d['seal']==sha4(ROOT/'seal4.json');continue
  pair=parent4(n,state);f=dest/f'{n}-{time.time_ns()}.zip';t=time.time()
  try:
   with zipfile.ZipFile(f,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:run_one(z,n,pair,cfg,pilot)
   write4(end,dict(start=t,seconds=time.time()-t,file=f.name,sha=sha4(f),size=f.stat().st_size,
         llm=len(blocked),mem=mem(),seal=None if pilot else sha4(ROOT/'seal4.json')))
   print(n,f.stat().st_size,round(time.time()-t,2),flush=True)
  except Exception:
   f.with_suffix('.error').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':main('--pilot' in sys.argv)




