"""Offline sensitivity. Hold observed stream constant, including numerical internal features, in induction memory only."""
from evaluate9 import *
def mse(p,y):return float(np.mean((np.array(p)-y)**2))
def audit(n,parent):
 d,_=load9(n)
 cases=list(panel(n));X=[];fore=[];raw=[];early=[]
 def load(i,t):
  return reload9((out/f'{n}-{i}-{t}.zip').read_bytes(),parent)
 end=load(0,108)
 for pair,y in cases:
  b,x,v,_,_,a,s=end.observe(pair,True)
  X.append((x,v,y,s))
 for i,z in enumerate(d['data']):
  p=load(i,36);q=load(i,108)
  assert encode(probe9(q,cases))==encode(z['probes'][-1])
  assert p.c.step_index==4745 and q.c.step_index==4817
  assert len(q.bank.ids)==252
  # The same branch-zero observer state and sensory descriptor are used for every bank.
  def observe(bank):
   h=[bank.infer(x,v) for x,v,y,s in X]
   return np.array([u['pred'] for u in h]),[int(np.lexsort((s,u['score']))[-1]) for u,(_,_,_,s) in zip(h,X)]
  a,_=observe(p.bank);early.append(a)
  original,chosen=observe(q.bank)
  frozen=copy.deepcopy(q.bank);frozen.loss=p.bank.loss.copy()
  f,choice=observe(frozen)
  for j in range(180,252):
   bank=end.bank
   x,v,y,act=[item[j] for item in (bank.x,bank.drift,bank.y,bank.act)]
   r=p.bank.infer(x,v);p.bank.revise(r,act,y);p.bank.encode(x,v,act,y,bank.ids[j])
  b,alt=observe(p.bank)
  if not i:assert np.allclose(b,original,rtol=0,atol=1e-12)
  fore.append(b)
  raw.append(dict(i=i,yoked=b,prefix=a,original=original,frozen=f,choice=chosen,alt=alt,freezeChoice=choice))
 y=np.array([r[2] for r in X])
 A=np.array(early);B=np.array(fore)
 return dict(n=n,raw=raw,y=y,metrics=dict(yokedPersistence=np.mean((A-A.mean(0))*(B-B.mean(0))),yokedRecovery=mse(A,y)-mse(B,y),yokedDist=mse(B,np.roll(B,1,0)),lossFreezeMSE=np.mean([mse(u['original'],u['frozen']) for u in raw]),freezeChoice=np.mean([np.array(u['choice'])!=u['freezeChoice'] for u in raw])))
if __name__=='__main__':
 p=origin();rows=[]
 for n in read('protocol9.json')['seeds']:
  check();rows.append(audit(n,p))
 with gzip.open('matched9.gz','xb') as h:h.write(encode(rows))
 m={k:stats([v['metrics'][k] for v in rows]) for k in rows[0]['metrics']}
 put('matched9.json',m);print(m)

