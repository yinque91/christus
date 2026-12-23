from readonly13 import *
from formation import Induction,sight
from routerXI import Router,risk
from world2 import Bench
import readonly13
from functools import lru_cache
readonly13.load12=lru_cache(1)(load12)
readonly13.get11=lru_cache(1)(get11)
def parents14(n):
 old=load13('rest',n)['logs'];pr=load13('probe',n);pop=[]
 for i,z in enumerate(old):
  d=readonly(n,i);q,_,r,u,l,H,A=d
  end=z['A'];post=pr[i]['own'] if pr[i] else None
  w=readonly13.load12('wake',n)['trials'][i]['live']['active']
  m=recover(post['predictor'] if post else w['predictor'],0)
  if post:r=restoreRouter(post['router'])
  else:r.W=np.array(end['W'])
  key='practice' if post else 'rest'
  with zipfile.ZipFile(Z13/f'{key}-{n}-{i}.zip') as f:
   with np.load(io.BytesIO(f.read('p.npz'))) as h:q.c.load_state_arrays({k[5:]:h[k] for k in h if k.startswith('core_')})
   q.bank=Induction()
   for k,v in json.loads(f.read('bank')).items():setattr(q.bank,k,np.asarray(v))
  assert q.c.step_index==5253+int(bool(post))
  q.reg=np.array(w['rows'][-1]['reg']);q.end=end
  q.sources=np.repeat([0,1,2],[184,36,24])
  if post:
   u=np.vstack([u,post['u']]);l=np.vstack([l,post['loss']]);A=np.r_[A,post['action']]
   H=np.vstack([H,q.bank.x[-1,10:18]]);q.sources=np.r_[q.sources,3]
  assert r.n==len(u)
  pop.append((q,m,r,u,l,H,A))
 return pop
def scenes(s,N,test=False):
 # Separate RNG streams. Each stream is sampled repeatedly, never copy an outcome.
 labs=[Bench(96021,k,s*1000+100*int(test)+k) for k in range(4)]
 for t in range(N):
  k=t%4;lab=labs[k];pair=lab.sample()
  yield k+4,pair,np.stack([lab.apply(j) for j in range(5)])
def encode_scene(data,cell):
 q,m,r,*_=data;src,pair,frames=cell
 x=q.bank.x[-1].copy();x[:8]=sight(pair[1]);x[8:10]=x[:2]-sight(pair[0])[:2];x[10:18]=codes(q.c)
 base=q.bank.infer(x,x[8:10])['pred']
 z=m.predict(x,q.reg,base)
 preds=np.stack([base,q.bank.infer(x,x[8:10],trim=True)['pred'],base+z[1]])
 u=r.input(x,q.reg,z[0])
 return src,u,preds,frames,x[:2]
def outcome(cell,a):
 src,u,pred,frames,start=cell;y=sight(frames[a])[:2]-start
 return src,u,pred[:,a],y,risk(pred[:,a],y)
def putgz(p,a):
 with gzip.open(p,'xb',compresslevel=1) as f:f.write(encode(a))
def getgz(p):
 with gzip.open(p) as f:return json.load(f)

