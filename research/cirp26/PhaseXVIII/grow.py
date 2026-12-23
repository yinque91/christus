import sys
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'PhaseXVII'))
from life import Life,folder,Medium
from innovation import *
from body import Bodies
import msvcrt
D=P/'data';D.mkdir(exist_ok=True)
def mutex(tag):
 f=(D/(tag+'.lock')).open('a+b');msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);return f
def safe():
 guard()
 while (P/'PAUSE').exists() and not (P/'STOP').exists():time.sleep(.5)
 if (P/'STOP').exists():raise InterruptedError
class Field(Medium):
 def step(self,action,load):
  u=action.copy()
  if self.law:
   u[:,0]=-self.law*action[:,1];u[:,1]=self.law*action[:,0]
  super().step(u,load)
class Sight(Bodies):
 def sense(self,w,**kw):
  x=super().sense(w,**kw)
  if w.skin:
   ray=x[:,:40].reshape(self.n,8,5)
   visible=ray[:,:,0]>0
   ray[:,:,3]=np.where(visible,.5+.32*w.skin+.15*(ray[:,:,3]-.5),0.)
   ray[:,:,4]=np.where(visible,.55*w.skin+.4*ray[:,:,4],0.)
  return x
class Scene(Life):
 def __init__(self,*args,law=0,skin=0,**kw):
  super().__init__(*args,**kw);self.args.update(law=law,skin=skin)
  self.w.__class__=Field;self.w.law=law;self.w.skin=skin;self.b.__class__=Sight
S=(-1,1)
def ancestor(k,r):return Life.restore(folder(k,r)/'state1920.npz')
def loc(k,r):return D/f'{k:02}_{r}'
def label(a,b):return f'L{a}V{b}'
def write(p,fn):
 if p.exists():raise FileExistsError(p)
 tmp=p.with_suffix(f'.{time.time_ns()}.tmp');fn(tmp);tmp.rename(p)
def npz(p,**arr):
 def fn(tmp):
  with tmp.open('xb') as f:np.savez_compressed(f,**arr)
 write(p,fn)
def train(k,r):
 path=loc(k,r);path.mkdir(exist_ok=True)
 src=ancestor(k,r)
 for a in S:
  for b in S:
   safe();n=label(a,b);h=Scene(groups(k)[:3],2501800+k,law=a,skin=b);h.d=copy.deepcopy(src.d)
   for step,size in [(384,384),(512,128)]:
    q=path/f'{n}_{step}.npz';l=path/f'{n}_{step}_log.npz'
    if q.exists():
     assert l.exists();h=Scene.restore(q);continue
    if step==512:h.w.law=h.w.skin=0
    frames=[h.step() for _ in range(size)]
    assert np.array_equal(h.d.core.steps,src.d.core.steps+step)
    if not l.exists():write(l,lambda p:store(p,frames))
    else:
     with np.load(l) as z:assert all(np.array_equal(z[key],v) for key,v in metrics(frames).items())
    write(q,h.save)
 print(k,r,usage(),flush=True)
def fingerprints():
 files=[P/'grow.py',P/'PROTOCOL.md',P.parent/'PhaseXVII/life.py',P.parent/'PhaseXVII/SHA256SUMS_XVII.txt',DATA/'genesis.npz',*ROOT.glob('*.py')]+[folder(k,r)/'state1920.npz' for k in range(32) for r in S]
 return {str(f.relative_to(P.parent)):digest(f) for f in files}
if __name__=='__main__':
 if sys.argv[1]=='seal':dump(P/'freeze.json',dict(time=time.time(),files=fingerprints(),seeds=list(range(2501800,2501832))))
 else:
  assert fingerprints()==read(P/'freeze.json')['files']
  i=int(sys.argv[1]);assert i in (0,1);lk=mutex('grow'+str(i))
  for k in range(i,32,2):
   for r in S:train(k,r)
