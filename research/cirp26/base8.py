from base7 import *
from revision7.learner import Rival,soft
from revision7.scenes import render
from revision7.revise import probe,evaluate
from math import comb
def folder(k):return root/('CIRP15-'+k)
def historical(n):return 142016+n%32
def statepath(n):return folder('A')/('terminal%d.npz'%(n%32))
def readback(n,m):
 with np.load(statepath(n),allow_pickle=False) as z:
  q=Rival(m)
  for k in z.files:
   if k=='pair':q.pair=tuple(z[k])
   elif k=='sources':q.sources=z[k].tolist()
   elif k in ('changes','links'):setattr(q,k,json.loads(str(z[k])))
   elif k!='mode':setattr(q,k,z[k].copy() if z[k].ndim else z[k].item())
  return q
def prepare():
 for n in range(32):
  check()
  if statepath(n).exists():continue
  m=old(n);q=Rival(m)
  h=fetch('study',historical(n))['E19']['full']['phases']
  for phase in h:
   for e in phase['log']:
    u=np.array(e['x']);x=options(u[:10],int(np.argmax(u[15:20])))
    a=e['a'];d=q.candidates(m.predict(x),x)
    assert np.allclose(d['w'],e['w']) and np.allclose(e['forecast'],d['result'])
    q.feedback(d,a,np.array(e['actual']),e['uid']);q.last=a
   for k in ['loss','W','sum','count','visits','edge','cov']:assert np.allclose(getattr(q,k),phase['state'][k]),k
  assert q.t==288
  with statepath(n).open('xb') as f:np.savez_compressed(f,**{k:json.dumps(v) if k in ('links','changes') else v for k,v in vars(q).items() if k!='memory'})
  assert np.array_equal(readback(n,m).cells,q.cells)
  print('verified',n,flush=True)
def save(k,t,n,data,stamp=None):
 p=folder(k)/f'{t}-{n}-{time.time_ns()}.gz'
 assert not blocked
 with gzip.open(p,'xb',compresslevel=1) as h:h.write(encode(data))
 put(folder(k)/f'{t}-{n}.idx',dict(file=p.name,sha=sha(p),stamp=stamp,time=time.time(),cpu=time.process_time(),mem=mem(),llm=0,parent=pid(n),seed=n))
def load8(k,t,n):
 h=read(folder(k)/f'{t}-{n}.idx');f=folder(k)/h['file'];assert sha(f)==h['sha'] and not h['llm']
 with gzip.open(f) as v:return json.load(v)
def guard8():
 check()
 while (root/'PAUSE8').exists():
  if (root/'STOP8').exists():raise SystemExit('STOP8')
  time.sleep(2);check()
 if (root/'STOP8').exists():raise SystemExit('STOP8')
 if sum(f.stat().st_size for k in 'ABC' for f in folder(k).glob('*') if f.is_file())>750*1024**2:raise SystemExit('quota')
def check8():
 p=read('PROTOCOL_VIII.json')
 for k,h in p['code'].items():assert sha(root/k)==h,k
 return p
def stat(x):
 if isinstance(x[0],dict):return {k:stat([r[k] for r in x]) for k in x[0]}
 a=np.array(x,float);mu=a.mean();half=2.04*a.std(ddof=1)/np.sqrt(len(a))
 return dict(mean=mu,ci=[mu-half,mu+half])
def compare(x):
 w=sum(float(v)>0 for v in x);l=sum(float(v)<0 for v in x);k=w+l
 p=min(1,2*sum(comb(k,i) for i in range(min(w,l)+1))/2**k)
 return dict(**stat(x),wins=w,losses=l,ties=len(x)-k,p=p)
if __name__=='__main__':prepare()
