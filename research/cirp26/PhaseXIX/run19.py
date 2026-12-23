from pathlib import Path
import sys,itertools
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'PhaseXVIII'))
from grow import Scene,loc,label,S,write,npz
from innovation import *
from medium19 import Medium19
import msvcrt
D=P/'data';D.mkdir(exist_ok=True)
def lock19(name):
 fh=(D/(name+'.lock')).open('a+b');msvcrt.locking(fh.fileno(),msvcrt.LK_NBLCK,1);return fh
def safe():
 guard()
 while (P/'PAUSE').exists() and not (P/'STOP').exists():time.sleep(.5)
 if (P/'STOP').exists():raise InterruptedError
def old(k,i):
 r,l,b=list(itertools.product(S,repeat=3))[i]
 return loc(k,r)/(label(l,b)+'_512.npz')
def path(k,i):return D/f'{k:02}_{i}'
def src(k,i):return Scene.restore(old(k,i))
class Env(Habitat):
 def __init__(self,*args,gate=0,**kw):
  super().__init__(*args,**kw);self.w.__class__=Medium19;w=self.w
  w.gate=gate;w.bypass=-1;w.external=np.zeros(2);w.lastDrive=np.zeros((w.n,2));self.args['gate']=gate
  if self.d.mode=='both':self.d.__class__=Innovation
 def step(self):
  f=super().step();f['drive']=self.w.lastDrive.copy();return f
def fresh(k,source,s,domain=0,wp=None):
 h=Env(groups(k)[:3],2601900+k+domain*10000,domain,gate=s)
 h.d=copy.deepcopy(source.d)
 if wp is not None:
  h.d.__class__=Development;h.d.mode='frozen';h.args['mode']='frozen'
  h.d.core.weights[:],h.d.core.pre[:]=wp
 return h
def run(k,i):
 d=path(k,i);d.mkdir(exist_ok=True);source=src(k,i)
 for s in S:
  safe();h=fresh(k,source,s)
  for t,size in [(192,192),(256,64)]:
   f=d/f'{s}_{t}.npz';l=d/f'{s}_{t}_log.npz'
   if f.exists():
    assert l.exists();h=Env.restore(f);continue
   if t==256:h.w.gate=0
   frames=[h.step() for _ in range(size)]
   assert np.array_equal(h.d.core.steps,source.d.core.steps+t)
   if not l.exists():write(l,lambda p:store(p,frames))
   else:
    with np.load(l) as z:assert all(np.array_equal(z[n],a) for n,a in metrics(frames).items())
   write(f,h.save)
 if i==7:print(k,usage(),flush=True)
def hashes():
 files=[P/f for f in ['run19.py','medium19.py','PROTOCOL.md']]+[P.parent/'PhaseXVIII/grow.py',P.parent/'PhaseXVII/life.py',DATA/'genesis.npz',*ROOT.glob('*.py')]+[old(k,i) for k in range(32) for i in range(8)]
 return {str(f.relative_to(P.parent)):digest(f) for f in files}
if __name__=='__main__':
 if sys.argv[1]=='seal':dump(P/'freeze.json',dict(code=hashes(),seeds=list(range(2601900,2601932)),time=time.time()))
 else:
  i=int(sys.argv[1]);assert i in [0,1];lk=lock19('run'+str(i));assert hashes()==read(P/'freeze.json')['code']
  for k in range(i,32,2):
   for j in range(8):run(k,j)
