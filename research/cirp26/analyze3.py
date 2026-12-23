from run3 import *
from lock3 import validate
from statistics import mean
from math import comb
from collections import Counter
def arr(z,path):
 with np.load(BytesIO(z.read(path+'.npz')),allow_pickle=False) as a:return {k:a[k] for k in a.files}
def awin(x):
 n=len([a for a in x if a!=0]);w=sum(int(a<0) for a in x);p=min(1,2*sum(comb(n,i) for i in range(max(w,n-w),n+1))/2**n)
 return dict(n=n,wins=w,p=p,delta=mean(x),passed=bool(p<=.025 and w>n/2 and mean(x)<0))
def direction(a,b):return (a*b).sum(-1)>0
def score(t,h,f,cost,idx,arm):
 y=t['effects'][:,1:];size=len(y)//4
 dy=f['final'][:,2:].reshape(-1,4,2);d0=h['final'][:,2:].reshape(-1,4,2)
 est=dy[size:];real=y[size:];base=d0[size:]
 err=((est-real)**2).sum(-1)
 right=direction(est,real);bad=~direction(base,real);warn=~direction(base,est)
 # Calibration of dominant in-model orientation. Means-only baseline has no probabilities.
 confidence=np.maximum(f['final'][size:,0],1-f['final'][size:,0])
 rate=right.mean(1)
 ece=0
 for j in range(5):
  group=(confidence>=.5+.1*j)&(confidence<.6+.1*j+1e-12 if j==4 else confidence<.5+.1*(j+1))
  if group.any():ece+=group.mean()*abs(confidence[group].mean()-rate[group].mean())
 dev=np.concatenate([f['dev'],f['final'][None,:size]])
 dr=((dev[:,:,2:].reshape(len(dev),size,4,2)-y[None,:size])**2).sum(-1).mean((1,2))
 completed=int((np.cumsum(cost)<=16).sum());progress=dr[1:]<dr[0]
 evidence=np.flatnonzero(progress[:-1]&progress[1:])
 return dict(mse=float(err.mean()),direction=float(right.mean()),dev_end=float(dr[-1]**.5),dev_start=float(dr[0]**.5),
  false=int(bad.sum()),detected=int((bad&warn).sum()),falsealarm=int((~bad&warn).sum()),correctold=int((~bad).sum()),
  cost=float(cost.sum()),gain=float(dr[0]-dr[completed]),percost=float((dr[0]-dr[-1])/cost.sum()),actions16=completed,
  affected=bool(dr[0]>6.25),latency=int(evidence[0]+1) if len(evidence) else 17,confidence=float(confidence.mean()),
  over=float((confidence>=.90).mean()),brier=float(((confidence[:,None]-right)**2).mean()),ece=float(ece),KL=float(f['KL'].sum()),
  different=int((idx!=f['naive'].reshape(len(idx),-1).argmax(1)).sum()),tests=int(len(err)*4))
def summarize(l):
 keys=['direction','gain','percost','cost','confidence','over','brier','ece','KL','different','dev_start','dev_end','actions16']
 out={k:mean(z[k] for z in l) for k in keys}
 a=[x['latency'] for x in l if x['affected']]
 out.update(rmse=mean(x['mse'] for x in l)**.5,recall=sum(x['detected'] for x in l)/max(1,sum(x['false'] for x in l)),
    specificity=1-sum(x['falsealarm'] for x in l)/max(1,sum(x['correctold'] for x in l)),affected=len(a),delay=mean(a) if a else None,
    unfixed=a.count(17),failing=sum(x['false'] for x in l))
 return out
def main():
 validate();cfg=read(ROOT/'design3.json');raw={};audit=[];inventory=[];cpu={k:[] for k in cfg['arms']}
 for seed in cfg['seeds']:
  folder=ROOT/'formal3';r=read(folder/f'{seed}.json');path=folder/r['file']
  assert digest3(path)==r['sha'] and r['seal']==digest3(ROOT/'seal3.json') and r['llm']==0
  with zipfile.ZipFile(path) as z:
   raw[seed]={}
   for k in cfg['kinds']:
    cases=raw[seed][k]={};t=arr(z,k+'/truth');inputs=arr(z,k+'/input');costs=inputs['cost'].reshape(cfg['steps'],-1)
    traces={a:arr(z,k+'/'+a+'/trace') for a in cfg['arms']}
    times=json.loads(z.read(k+'/cpu.json'))
    for arm,f in traces.items():
     cpu[arm].append(times[arm]);idx=f['chosen']
     if arm in 'CHI':
      assert np.array_equal(idx,traces['A']['chosen']) and np.array_equal(f['after'],traces['A']['after'])
     if arm=='C':assert np.array_equal(f['final'],traces['A']['final'])
     hashes=json.loads(z.read(k+'/'+arm+'/hashes.json'))
     assert all(not x[2] and (arm!='H' or x[0]==x[1]) for x in hashes)
     cost=costs[np.arange(len(idx)),idx];assert cost.sum()<=24
     cases[arm]=score(t,traces['H'],f,cost,idx,arm)
    a=traces['A'];h=traces['H'];old=int(h['key'])
    inventory.append([seed,k,old,int(a['last'].argmax()),float(a['last'].max()),int((a['top'][1:]!=a['top'][:-1]).sum())])
    for i,chosen in enumerate(a['chosen']):
     slot,act=divmod(int(chosen),5)
     rival=int(a['naive'][i].argmax())
     support=a['spread'][i,slot]
     if chosen!=rival and support>1e-10:
      audit.append(dict(seed=seed,kind=k,t=i,slot=slot,command=act,other=rival,spread=float(support),
        old_confidence=float(h['p'][i,slot]),old_wrong=bool(act and not direction(h['pred'][i,slot,act]-h['pred'][i,slot,0],t['actions'][i*4+slot,act])),
        KL=float(a['KL'][i]),top=int(a['top'][i]),file=r['file']))
 means={};indiv={}
 for a in cfg['arms']:
  rows=lambda k:[x[k][a] for x in raw.values()]
  means[a]=summarize([v for k in 'ABCDEF' for v in rows(k)])
  indiv[a]=[mean(seed[k][a]['mse'] for k in 'ABCDEF')**.5 for seed in raw.values()]
  means[a].update(primary=mean(indiv[a]),cpu=mean(cpu[a]))
 summary=dict(groups=means,endpoints=indiv,domains={k:{a:summarize([s[k][a] for s in raw.values()]) for a in cfg['arms']} for k in cfg['kinds']},
   tests={a:awin([x-y for x,y in zip(indiv['A'],indiv[a])]) for a in 'BF'},candidates=len(audit),contradicted=sum(x['old_wrong'] for x in audit))
 write(ROOT/'scores3.json',raw);write(ROOT/'trace3.json',dict(candidates=audit,inventory=inventory));write(ROOT/'outcome3.json',summary)
 print(summary['tests'])
 for k,v in means.items():print(k,*(round(v[m],4) for m in ('primary','gain','direction','recall','specificity','delay','confidence','ece')))
if __name__=='__main__':main()

