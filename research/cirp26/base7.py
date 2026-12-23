from base6 import *
from units6 import Graph,fit,loss
from verify11 import load as rebuild
from formation import Probe,sight,corestep
from practice6 import row,options
from world2 import Bench,draw
from inquiry3 import sense
import sys
dst=root/'raw7'
def pid(n):return 132000+n%32
def old(n):
 d=get('main',pid(n));g=d['training']['graph'];m=Graph.__new__(Graph);m.__dict__.update(g)
 for key in ('x','y','mu','scale','proj'):setattr(m,key,np.asarray(g[key]))
 m.coef={k:np.array(v) for k,v in m.coef.items()}
 return m
def restore7(n,base):
 with zipfile.ZipFile(root/f'raw6/pixels-{pid(n)}.zip') as z:
  b,c=rebuild(z,'at_birth','',*base);p=Probe(b,c,'A')
  info=json.loads(z.read('at_birth.state.json'))['old_induction']
  for k,v in info.items():
   setattr(p.bank,k,[np.array(x) for x in v] if k in ('x','y','drift') else np.array(v) if k in ('loss','active','cut') else v)
  assert len(p.bank.ids)==144 and c.step_index==4709 and b.params()==get('main',pid(n))['training']['events'][-1]['params']
  return p
def gate():
 check()
 while (root/'PAUSE7').exists():
  if (root/'STOP7').exists():raise SystemExit('stop')
  time.sleep(1);check()
 if (root/'STOP7').exists() or sum(f.stat().st_size for f in dst.iterdir())>800*1024**2:raise SystemExit('stop/quota')
def fetch(label,n):
 idx=read(dst/f'{label}-{n}.idx');p=dst/idx['file']
 assert idx['sha']==sha(p) and not idx['llm']
 with gzip.open(p) as z:return json.load(z)
def freeze7(file,inputs,config):
 config.update(time=time.time(),files={s:sha(root/s) for s in inputs+['ORIGIN_VII.json','base7.py','SHA256SUMS_VI.txt']},parent=sha(root/'SHA256SUMS_VI.txt'),stop='all registered pairs; PAUSE7 STOP7; disk 7GiB, RAM/commit 900MiB, raw7 800MiB; retain failures, no optional stopping, no exclusions',stats='paired seed as unit. descriptive 95% Student t df31; 6 two-sided exact sign tests removing exact ties; family .05/6. Power .825 for .80 win probability with 32 unique parents. No duplicate genealogy counted as independent.')
 put(file,config)
def verify7(file):
 d=read(file)
 for s,h in d['files'].items():assert sha(root/s)==h,s
 return d
def runset(label,seeds,fn,protocol=None):
 lock=(root/'guard7.lock').open('a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 for n in seeds:
  gate();idx=dst/f'{label}-{n}.idx'
  if idx.exists():fetch(label,n);continue
  start=time.time();c=time.process_time();path=dst/f'{label}-{n}-{time.time_ns()}.gz'
  try:
   d=fn(n);assert not blocked
   with gzip.open(path,'xb',compresslevel=1) as f:f.write(encode(d))
   put(idx,dict(file=path.name,seed=n,parent=pid(n),sha=sha(path),llm=len(blocked),mem=mem(),cpu=time.process_time()-c,t=start,seconds=time.time()-start,protocol=sha(root/protocol) if protocol else None))
   print(label,n,round(time.time()-start,2),path.stat().st_size,flush=True)
  except Exception:
   path.with_suffix('.failure').write_text(traceback.format_exc(),'utf8');raise

