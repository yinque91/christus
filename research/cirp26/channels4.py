"""Independent process. Causal cuts on the learned-method pathway. Never inject choices."""
from perform4 import *
from register4 import verify4
from statistics import mean
def stream(z,label):
 with np.load(BytesIO(z.read(label+'/raw.npz')),allow_pickle=False) as d:
  return list(zip(zip(d['images'],d['extra'],d['cmd'],d['phase']),d['outcomes']))
def loadz(z,key):return json.loads(z.read(key+'.json'))
def source4(n):
 folder=DEST/'formal4';idx=read4(folder/f'{n}.json')
 assert idx['seal']==sha4(ROOT/'seal4.json') and not idx['llm'] and sha4(folder/idx['file'])==idx['sha']
 return zipfile.ZipFile(folder/idx['file'])
def learn4(parent,events,tests,cut,n,out):
 p,s=copy.deepcopy(parent);b=p.b;lib=Library()
 if cut in ('M','R','K'):
  mod=dict(M=M,R=R,K=K)[cut];b.off=(mod,);b.net.z[mod].fill(0)
 rng=np.random.default_rng([n,3319]);learn=[];ints=[];top=[]
 for j,(preview,responses) in enumerate(events):
  if cut=='core':b.core.fill(0)
  obs=one(p,s,lib,'A',preview,lambda a:responses[a],True,cut)
  learn.append(obs);ints.append(np.r_[b.net.z.ravel(),b.core,b.reg.project(),b.attention])
  if (j+1)%8==0:
   lib.develop('G' if cut=='short' else 'A',rng);top.append(lib.bank)
 if cut=='core':b.core.fill(0)
 forecast=[one(p,s,lib,'A',pr,lambda a:dst[a],False,cut) for pr,dst in tests]
 store(out,cut+'/history',learn);store(out,cut+'/predictions',forecast)
 store(out,cut+'/stages',top);array(out,cut+'/internal',values=ints)
 snapshot4(out,cut+'/state',p,s,lib)
 return learn,forecast,top,ints
def choices(v):return [t[0] for a in v for t in a['steps']]
def probs(v):return [a['evidence'][-1]['p'] for a in v]
def analyse(n,base,dest):
 parent=parent4(n,base);f=dest/f'{n}-{time.time_ns()}.zip';cuts={}
 with source4(n) as z,zipfile.ZipFile(f,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as out:
  learn=stream(z,'learn');tests=stream(z,'novel')
  truth=loadz(z,'novel/oracle')
  def loss(results):return mean((r-v['role'])**2 for r,v in zip(probs(results),truth) if v['kind']!='C')
  old=loadz(z,'arms/A/train');stored=loadz(z,'arms/A/test')
  for cut in ('full','M','R','K','core','short'):
   u,v,t,internals=learn4(parent,learn,tests,cut,n,out)
   if cut=='full':
    ref=t;refint=internals
    assert choices(old)==choices(u) and choices(stored)==choices(v)
    assert np.array_equal(probs(stored),probs(v))
    assert [o['params'] for o in old]==[r['params'] for r in u]
    assert encode(t[-1])==encode(loadz(z,'arms/A/final')['bank'])
   cuts[cut]=dict(training_flips=sum(a!=b for a,b in zip(choices(old),choices(u))),
      held_flips=sum(a!=b for a,b in zip(choices(stored),choices(v))),Brier=loss(v),
      forecast_change=float(np.mean(abs(np.array(probs(stored))-probs(v)))),
      internal=float(np.mean(abs(np.array(refint)-internals))),changes=sum(a!=b for a,b in zip(t,ref)),final_changed=t[-1]!=ref[-1])
 assert not blocked
 write4(dest/f'{n}.json',dict(file=f.name,sha=sha4(f),seed=n,cuts=cuts,llm=len(blocked)))
def main():
 verify4();d=DEST/'channels4';d.mkdir(exist_ok=True)
 g=(ROOT/'cuts4.lock').open('a+b');msvcrt.locking(g.fileno(),msvcrt.LK_NBLCK,1)
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
 if not (d/'plan.json').exists():write4(d/'plan.json',dict(sha=sha4(Path(__file__)),time=time.time(),scope='32 paired full replays; one module off or direct core output zero or restrict recent method history only. Same input streams and action menus. Descriptive causal cuts.'))
 assert sha4(Path(__file__))==read4(d/'plan.json')['sha']
 base=parents();rows=[];deadline=time.time()+1200
 for n in read4(ROOT/'protocol4.json')['seeds']:
  while not (DEST/'formal4'/f'{n}.json').exists():
   if time.time()>deadline:raise SystemExit('waiting limit')
   gate4(d);time.sleep(3)
  gate4(d)
  if not (d/f'{n}.json').exists():analyse(n,base,d);print(n,flush=True)
  item=read4(d/f'{n}.json');assert sha4(d/item['file'])==item['sha']
  rows.append(item['cuts'])
 report={c:{k:mean(q[c][k] for q in rows) for k in rows[0][c]} for c in rows[0]}
 write4(d/'summary.json',report);print(report)
if __name__=='__main__':main()

