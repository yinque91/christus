from pathlib import Path
import sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'CHRISTUS-EARTH'))
from innovation import *
from world import World
import msvcrt
R=P/'data';R.mkdir(exist_ok=True)
def lease(name):
 f=(R/(name+'.lock')).open('a+b');msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);return f
class Medium(World):
 def nature(self):
  super().nature()
  if self.spin:
   a=.32*self.spin
   self.v=self.v@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
class Life(Habitat):
 def __init__(self,*a,spin=0,**kw):
  super().__init__(*a,**kw)
  self.w.__class__=Medium;self.w.spin=spin;self.args['spin']=spin
  if self.d.mode=='both':self.d.__class__=Innovation
def folder(k,s):return R/f'{k:02}_{s}'
def sample(k,s):
 p=folder(k,s);p.mkdir(exist_ok=True)
 ids=groups(k)[:3];h=Life(ids,2401700+k,spin=s)
 for start in range(0,1920,384):
  end=start+384;guard()
  while (P/'PAUSE').exists() and not (P/'STOP').exists():time.sleep(.5)
  if (P/'STOP').exists():raise InterruptedError
  dest=p/f'state{end}.npz'
  if dest.exists():
   h=Life.restore(dest);assert h.w.tick==end and (p/f'log{end}.npz').exists();continue
  if start==1536:h.w.spin=0
  frames=[h.step() for _ in range(384)]
  for name,fn in [('log',lambda f:store(f,frames)),('state',h.save)]:
   a=p/f'{name}{end}.npz';temp=p/f'{name}{end}.{time.time_ns()}.tmp'
   fn(temp)
   if a.exists():assert digest(a)==digest(temp)
   else:temp.rename(a)
 print(k,s,h.w.tick,round(usage(),1),flush=True)
def seal():
 files=[P/'life.py',P/'PROTOCOL.md',DATA/'genesis.npz',ROOT/'SHA256SUMS_XVI.txt',*ROOT.glob('*.py')]
 return {str(f.relative_to(P.parent)):digest(f) for f in files}
if __name__=='__main__':
 if sys.argv[1]=='seal':
  dump(P/'design.json',dict(time=time.time(),files=seal(),seeds=list(range(2401700,2401732))))
 else:
  assert seal()==read(P/'design.json')['files']
  i=int(sys.argv[1]);assert i in [0,1];lk=lease('life'+str(i))
  for k in range(i,32,2):
   for s in (-1,1):sample(k,s)
