"""Post-hoc single-step decomposition, never updates original study."""
from analyze7 import *
from revision7.learner import soft
def calculate():
 rows=[];pairs=[]
 for n in range(144000,144032):
  doc=fetch('confirm',n);losses=np.zeros(23);losses[1:]=np.log1p(144)
  per=[]
  for j,r in enumerate(doc['rows']):
   w=soft(-losses);assert np.allclose(w,r['d']['w'],rtol=1.e-12,atol=1.e-14)
   x=r['chosen']['full'];y=np.array(r['outcome']);p=np.array(r['d']['pred'])[x]
   cost=np.log1p(((p-y)**2).sum(1)/2);old=losses.copy()
   losses=.93*old+cost;losses-=losses.min();q=soft(-losses)
   if not r['pre'] or not r['flags'][x]:continue
   gap=old[1:]-old[0];support=cost[0]-cost[1:]
   rows.append(dict(seed=n,j=j,prior=w[0],historyGap=gap,feedbackGain=support,following=q[0],withoutHistory=soft(-cost)[0],better=int((support>0).sum()),edge=float(np.min(.93*gap-support))))
   per.append([w[0],q[0],soft(-cost)[0]])
  if per:pairs.append(dict(prior=np.mean(per,0)[0],post=np.mean(per,0)[1],only=np.mean(per,0)[2]))
 r=dict(rows=rows,contributingSeeds=len(pairs),better=sum(a['better']>0 for a in rows),stillBest=sum(a['edge']>0 for a in rows),still90=sum(a['following']>.9 for a in rows),onlyBest=sum(a['better']==0 for a in rows),medianMargin=np.median([a['edge'] for a in rows]),conditionalMeans={k:np.mean([a[k] for a in pairs]) for k in pairs[0]})
 put('CREDIT_VII.json',r);r.pop('rows');print(r)
if __name__=='__main__':calculate()
