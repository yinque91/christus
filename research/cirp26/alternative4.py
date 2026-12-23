"""Secondary read-only checks. Same-bank, all pairs of verification actions."""
from analysis4 import *
from itertools import combinations
def run():
 verify4();ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
 deadline=time.time()+1500;out=[];sets=np.array(list(combinations(range(1,11),2)))
 for n in read4(ROOT/'protocol4.json')['seeds']:
  while not (DEST/'formal4'/f'{n}.json').exists():
   if time.time()>deadline:raise TimeoutError()
   gate4(DEST/'formal4');time.sleep(3)
  with source4(n) as z:
   truth=loadz(z,'novel/oracle');logs=loadz(z,'arms/A/test');bank=forest(loadz(z,'arms/A/final')['bank'])
   with np.load(BytesIO(z.read('novel/raw.npz'))) as q:
    ys=q['outcomes'];images=q['images']
   for k,(item,t) in enumerate(zip(logs,truth)):
    x=np.array(item['inputs']);Y=np.stack([sight(y)[:2]-sight(p[1])[:2] for y,p in zip(ys[k],images[k])])
    m=outputs(bank,x);sq=np.sum((m-Y[:,None])**2,2)
    selected=[a[0] for a in item['steps']];e=item['evidence'][-1]
    ids=np.c_[np.zeros(45,int),sets]
    cost=np.log1p(sq[ids]/2).sum(1);w=np.exp(-2*(cost-cost.min(1,keepdims=True)));w/=w.sum(1,keepdims=True)
    raw=w@np.array(e['dependent'])
    prob=.5+(raw-.5)*e['separation']*np.exp(-sq[ids].mean(1).min(1)/8)
    target=sets.tolist().index(sorted(selected))
    assert abs(prob[target]-e['p'])<1e-9
    gap=np.array([a[0]!=a[2] or a[1]!=a[3] for a in t['latent']])
    def high(v):return bool((v>.9 and not t['role']) or (v<.1 and t['role']))
    # Same evidence treated as independent repeats solely for the confidence stress probe.
    repeated=[]
    for r in (1,8,128):
     v=np.exp(-2*r*(cost[target]-cost[target].min()));r0=float(v@e['dependent']/v.sum())
     z0=.5+(r0-.5)*e['separation']*e['support']
     repeated.append([r,r0,z0,high(r0),high(z0)])
    out.append(dict(seed=n,id=k,kind=t['kind'],role=t['role'],layout=t['layout'],chosen=selected,
       selected_delta=float((e['p']-t['role'])**2),random=float(np.mean((prob-t['role'])**2)),
       witnessed=bool(gap[selected].any()),random_witness=float(gap[sets].any(1).mean()),repeated=repeated))
 report={}
 for g in 'ABC':
  sub=[r for r in out if r['kind']==g]
  report[g]={k:mean(r[k] for r in sub) for k in ('selected_delta','random','witnessed','random_witness')}
  report[g]['overconfidence']=[[sum(row['repeated'][i][k] for row in sub) for k in (3,4)] for i in range(3)]
 print(report);write4(DEST/'alternative4.json',dict(summary=report,rows=out))
if __name__=='__main__':run()

