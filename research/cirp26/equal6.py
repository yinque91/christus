"""Post hoc, exhaustive matched-cost reference. Evaluation only, no updates to the learner."""
from analyze6 import stats,compare
from base6 import *
from practice6 import incident,options,sense,sight
from units6 import Graph
from itertools import product
import sys
def assess(d):
 n=d['n'];g=d['training']['graph']
 m=Graph.__new__(Graph);m.__dict__.update(g);m.mu=np.array(m.mu);m.scale=np.array(m.scale)
 seq=np.array(list(product(range(5),repeat=3)))
 keep=np.sum(seq!=0,axis=1)
 distinct=np.array([len(set(a))==3 for a in seq])
 rows=[]
 for r in d['agency']:
  k=r['kind']
  if k not in ['A','D']:continue
  pair,start,table,receipts=incident(n,r['j'],k,r['domain'])
  x=sense(pair[None])[0];forecasts=np.array([m.predict(options(x,last)) for last in range(5)])
  y=sight(table[0][start])[:2]-x[:2]
  log=np.full(len(seq),-.5*np.log1p(((forecasts[0,start]-y)**2).sum()/4))
  last=np.full(len(seq),start)
  for j in range(3):
   a=seq[:,j];cmd=a*np.array(receipts[j+1])[a]
   obs=np.array([sight(f)[:2]-x[:2] for f in table[j+1]])[a]
   log+=.5*(np.log1p(((obs-y)**2).sum(1)/4)-np.log1p(((forecasts[last,cmd]-obs)**2).sum(1)/4))
   last=a
  p=1/(1+np.exp(-log))
  act=r['runs']['A'];ids=[e['a'] for e in act[1:]]
  chosen=np.where((seq==ids).all(1))[0][0];assert abs(p[chosen]-act[-1]['p'])<1.e-8
  mask=keep==keep[chosen];scores=(p-int(k=='A'))**2
  rows.append(dict(kind=k,j=r['j'],domain=r['domain'],chosen=chosen,seq=ids,p=p,actual=scores[chosen],uniform=scores[mask].mean(),unique=scores[mask&distinct].mean() if (mask&distinct).any() else None,all=scores.mean()))
 return rows
if __name__=='__main__':
 name='equal_protocol6.json'
 if 'freeze' in sys.argv:
  freeze(['equal6.py','practice6.py','units6.py','base6.py','PROTOCOL_VI.json'],name,dict(seeds=verify('PROTOCOL_VI.json')['seeds'],type='posthoc retrospective all matched A/D initial events, 125 sequences each; conditional on realized #nonzero. Contrast full vs unrestricted uniform, cost matched uniform, cost matched distinct. No evidence substitution.'))
 else:
  guard=lock6();summary=[]
  for n in verify(name)['seeds']:
   safe()
   if not (root/f'raw6/equal-{n}.idx').exists():archive('equal',n,assess(get('main',n)))
   a=get('equal',n)
   summary.append({k:np.mean([r[k] for r in a]) for k in ['actual','uniform','unique','all']})
  r=dict(summary=stats(summary),paired={k:compare([a[k]-a['actual'] for a in summary]) for k in ['uniform','unique','all']},rows=summary)
  print(r['summary'],r['paired']);put('EQUAL_COST_VI.json',r)

