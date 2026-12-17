import branch
from brain10 import *
from migrate10 import sha
import time,sys,platform
data=Path('data')
def sequences():
 p=archive()
 assert len(p)==40
 return p[:24],p[24:]
def train(b,paths):
 for f,g in zip(paths,paths[1:]):
  b.prepare(pixels(f));b.learn([0,0,0],pixels(g))
 return b
def test(b,paths):
 out=[]
 # Clone for each query to hold all parameters fixed.
 for f,g in zip(paths,paths[1:]):
  n=copy.deepcopy(b);n.prepare(pixels(f));p,_=n.predict([0,0,0])
  out.append(float(abs(tiles(pixels(g))-p).mean()))
 return out
def anchors(b,paths):
 out=[]
 for f in paths:
  n=copy.deepcopy(b);n.prepare(pixels(f));out.append(n.net.wire.ravel())
 return np.array(out)
def recon(b,paths):
 return float(np.mean([((fields(pixels(p))[:,None]-b.eye.protos)**2).mean(-1).min(1).mean() for p in paths]))
def run():
 start=time.monotonic();data.mkdir(exist_ok=True)
 u=branch.load();bank=u.self_state['prospection_v1']
 a,h=sequences()
 past=sorted(Path('../Sight07/live-bc57163f').glob('frame*.png'))+sorted(Path('../Sight07/live-f653c40c').glob('frame*.png'))+archive()[:28]
 assert len(past)==64
 audio=bank['senses']['audio']['rows']
 def make(mode):
  b=init(bank['core'],mode)
  for r in audio:b.hear([r[k] for k in ('level','peak','spectrum')])
  return b
 results={}
 for mode in ('learn','fixed','frozen','random'):
  m=make(mode)
  if mode=='learn':
   before=m.net.edge.copy();early=anchors(m,a[:8])
  train(m,a)
  errors=test(m,h)
  results[mode]=dict(mae=float(np.mean(errors)),errors=errors)
  if mode=='learn':
   late=anchors(m,a[:8]);cos=[float(unit(x)@unit(y)) for x,y in zip(early,late)]
   result10=dict(cosine=cos,median=float(np.median(cos)),movement=float(np.linalg.norm(before-m.net.edge)))
   m.dump(data/'offline.npz')
   np.savez_compressed(data/'anchors.npz',early=early,late=late)
 b=make('learn');train(b,past[:32])
 b.dump(data/'mid.npz');r=Cortex.restore(data/'mid.npz')
 r.dump(data/'restore.npz')
 with np.load(data/'mid.npz') as x,np.load(data/'restore.npz') as y:
  exact=all(np.array_equal(x[k],y[k]) for k in x.files)
 initial=recon(r,past[:8]);a0=test(r,past[32:36]);train(r,past[31:]);a1=test(r,past[32:36])
 drift=recon(r,past[:8])/max(1.e-12,initial)-1
 r.dump(data/'long.npz')
 out=dict(seed=61993,python=sys.version,platform=platform.platform(),numpy=np.__version__,seconds=time.monotonic()-start,
  sources={str(p):sha(p) for p in set(a+h+past)},audio_rows=len(audio),audio_source='4493/prospection_v1/senses/audio',
  E02=results['learn']['mae']<results['fixed']['mae'],E03=all(results['learn']['mae']<results[k]['mae'] for k in ['frozen','random']),
  methods=results,E07=dict(exact=exact,drift=drift,before=a0,after=a1,passed=bool(exact and drift<=.1 and a0!=a1)),E10=result10)
 result10['passed']=result10['median']>=.8 and result10['movement']>0 and results['learn']['mae']<results['frozen']['mae']
 with (data/'offline.json').open('x') as f:json.dump(out,f,indent=1)
 print({k:v['mae'] for k,v in results.items()},out['E07'],result10)
if __name__=='__main__':run()
