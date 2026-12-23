"""Descriptive negative control on the archived counterfactual surface only."""
from base6 import *
from analyze6 import compare,stats
from itertools import product
rows=[]
for n in verify('PROTOCOL_VI.json')['seeds']:
 a=get('equal',n);b=[r for r in get('main',n)['agency'] if r['kind'] in ('A','D')]
 assert len(a)==len(b)==24
 q=[]
 for r,event in zip(a,b):
  indices=[j for j,t in enumerate(product(range(5),repeat=3)) if len(set(t))==3 and 0 not in t and event['start'] not in t]
  assert len(indices)==6 and 0 not in r['seq']
  q.append(np.mean((np.array(r['p'])[indices]-int(r['kind']=='A'))**2))
 rows.append(dict(n=n,control=np.mean(q),selected=np.mean([r['actual'] for r in a])))
r=dict(rows=rows,control=stats([a['control'] for a in rows]),gain=compare([a['control']-a['selected'] for a in rows]),type='Post hoc equal cost, different from starter and distinct within episode, six permutations, evaluator only')
print(r['control'],r['gain']);put('EXCLUSION_VI.json',r)
