from recalc6 import *
from itertools import product
import math
if __name__=='__main__':
 diff=[];sequences=list(product(range(5),repeat=3))
 appearance=load('APPEARANCE_VI.json')['rows'];cost=load('EQUAL_COST_VI.json')['rows']
 for j,n in enumerate(load('PROTOCOL_VI.json')['seeds']):
  d=raw('main',n);g=d['training']['graph'];a=raw('appearance',n)
  vals=[[],[]]
  for v in a:
   assert max(abs(i-k) for i,k in zip(*v['y']))<1e-8
   for i in range(2):vals[i].append(mse([v['y'][i]],[predict(g,v['x'][i])]))
  diff.extend(abs(st.mean(vals[i])-appearance[j]['full'][k]) for i,k in enumerate(['base','tone']))
  q=raw('equal',n);scores=[]
  for e in q:
   assert sequences[e['chosen']]==tuple(e['seq'])
   scores.append(st.mean((p-int(e['kind']=='A'))**2 for p,t in zip(e['p'],sequences) if 0 not in t))
  diff.append(abs(st.mean(scores)-cost[j]['uniform']))
 assert max(diff)<1e-8
 print('PASS 1536 appearance pairs and 768 cost controls, max discrepancy',max(diff))
