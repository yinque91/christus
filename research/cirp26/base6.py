import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from study import *
from init6 import root,prev,d5,read,sha,put
from restore4 import parent4
from cirp import K,M,R
from collections import Counter
import gzip
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
def lock6():
 f=(root/'g6.lock').open('a+b');msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);return f
def safe():
 check()
 while (root/'PAUSE6').exists() or min(mem())<1000*1024**2:
  if (root/'STOP6').exists():raise SystemExit('stopped')
  time.sleep(3)
 if (root/'STOP6').exists():raise SystemExit('stopped')
 if sum(f.stat().st_size for f in (root/'raw6').glob('*'))>900*1024**2:raise SystemExit('storage')
def archive(label,n,d):
 path=root/'raw6'/f'{label}-{n}.gz'
 assert not blocked
 with gzip.open(path,'xb',compresslevel=2) as f:f.write(encode(d))
 put(path.with_suffix('.idx'),dict(file=path.name,sha=sha(path),n=n,llm=len(blocked),cpu=time.process_time(),mem=mem(),at=time.time()))
def get(label,n):
 f=root/'raw6'/f'{label}-{n}.gz'
 assert sha(f)==read(f.with_suffix('.idx'))['sha']
 with gzip.open(f) as h:return json.load(h)
def freeze(files,name,config):
 config.update(time=time.time(),code={s:sha(root/s) for s in files},parent=sha(root/'origin6.json'),inherited={f.name:sha(f) for f in root.glob('*.py') if not f.stem.endswith('6')},stop='all pairs, preserve failures; pause/stop/resources; no exclusions',statistics='seed paired mean, t95 df31 2.04, descriptive secondary, two-sided exact sign primary, ties removed. Detect large win probability 0.8 vs .5 at 32 pairs; no posthoc extension',llm=0)
 put(name,config)
def verify(name):
 d=read(name)
 for f,h in {**d['code'],**d['inherited']}.items():assert sha(root/f)==h,f
 assert sha(root/'origin6.json')==d['parent']
 return d
def pairid(n):return 96021+n%32
def save_parent(n,parent):
 from perform4 import snapshot4,Library
 path=root/'raw6'/f'parent-{n}.zip'
 if not path.exists():
  with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:snapshot4(z,'inherited',*parent,Library())

