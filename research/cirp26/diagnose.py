"""Post hoc sensitivity, never used by the original experiment."""
from verify11 import *
from statistics import mean
def gain(pairs):
 # Estimate a single nonnegative slope from observed practice outcomes only.
 xx=xy=0.
 for x,p,y in pairs:
  d=p-x;xx+=d@d;xy+=d@(y-x)
 return float(np.clip(xy/max(1.e-16,xx),0,1))
def run():
 verify();history=parents();root=ROOT/'diagnostic';root.mkdir(exist_ok=True)
 out=[]
 for seed in read(ROOT/'protocol.json')['seeds']:
  check();p=root/f'{seed}.json'
  if p.exists():out.append(read(p)['stats']);continue
  b,c,r,g=reopen(seed,'A',8,history)
  with zipfile.ZipFile(ROOT/'formal'/read(ROOT/'formal'/f'{seed}.json')['file']) as z:
   a=[];trajectory=json.loads(z.read('summary.json'))
   for j in range(8):
    h=json.loads(z.read(f'{seed}/A/{j}.before.json'));res=json.loads(z.read(f'{seed}/A/{j}.after.json'))
    a.append((tiles(np.array(h['frame'])/255.),np.array(h['policy']['preds'][h['chosen']]),np.array(res['actual'])))
   scale=gain(a)
   passive,_=load(z,'B',8,*history);passive.blind=False
  tests=[];quiet=[]
  for kind in [1,2,3]:
   g=Scene(seed+500000,kind)
   for t in range(4):
    pic=g.frame()/255.;x=tiles(pic);opts=targets(pic);act=opts[t+1]
    pred,_,m=trial(b,pic,act);m.blind=True
    ref=trajectory['A']['tests'][12+(kind-1)*4+t]
    equal(pred,ref['pred'])
    vectors={'A':pred,'A_no_motor':m.predict(act)[0],'B_motor_restored':trial(passive,pic,act)[0],'persistence':x,'A_scaled':x+scale*(pred-x)}
    y=tiles(g.step(act)/255.);equal(y,ref['target'])
    tests.append(dict(domain=kind,t=t,predictions={k:v.tolist() for k,v in vectors.items()},target=y.tolist(),errors={k:mae(v,y) for k,v in vectors.items()}))
  # Dynamics under withdrawal. No changes to live state, no perception or new costs.
  other=copy.deepcopy(b.reg);other.fast*=0;other.mid*=0;other.long*=0
  real=copy.deepcopy(b.reg)
  for t in range(129):
   if t in [0,1,8,32,128]:
    quiet.append(dict(tick=t,gap=[float(np.linalg.norm(getattr(real,k)-getattr(other,k))) for k in ('fast','mid','long')],projection=real.project().tolist()))
   for reg in [real,other]:reg.observe(np.zeros(40),0.,0.,np.zeros(12))
  stats={k:mean(v['errors'][k] for v in tests) for k in vectors}
  stats.update(scale=scale,fast128=quiet[-1]['gap'][0],mid128=quiet[-1]['gap'][1],slow128=quiet[-1]['gap'][2],slow0=quiet[0]['gap'][2])
  write(p,dict(stats=stats,tests=tests,quiet=quiet));out.append(stats)
 report={k:mean(v[k] for v in out) for k in out[0]}
 write(root/'summary.json',report);print(report)
if __name__=='__main__':run()

