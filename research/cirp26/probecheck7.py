"""Recalculate fresh boundary test without numerical research modules."""
from recalculate7 import *
import collections
rows=[];heads=collections.Counter();samples=[]
for n in read('replicate_protocol7.json')['seeds']:
 d=raw('confirm',n);events=d['rows'];num=0;exp=0;got=collections.Counter(dict.fromkeys(events[0]['chosen'],0));window=got.copy()
 for j,r in enumerate(events):
  w=r['d']['w'];pred=r['d']['pred']
  approved=j>=16 and all(q['error']<4 for q in events[j-3:j]) and w[0]>.75
  assert approved==r['pre']
  for a,z in enumerate(pred):
   mu=[sum(i*p for i,p in zip(w,col)) for col in zip(*z)]
   score=sum(v*sum((x-y)**2 for x,y in zip(row,mu)) for row,v in zip(z,w))
   count=sum(q['chosen']['full']==a for q in events[:j])
   assert abs(score/(1+count)-r['scores']['full'][a])<1e-8
  for k,score in r['scores'].items():
   idx=max(range(5),key=lambda x:(score[x],r['tie'][x]));assert r['chosen'][k]==idx
   if j>=16:window[k]+=r['flags'][idx]
   if approved:got[k]+=r['flags'][idx]
  if approved:
   num+=1;exp+=sum(r['flags'])/4
   if r['flags'][r['chosen']['full']]:
    heads[n]+=1
    samples.append(dict(seed=n,step=j,probability=w[0],key=r['chosen']['full'],error=r['error'],oldWeightAfter=events[j+1]['d']['w'][0] if j<47 else None,earlierErrors=[q['error'] for q in events[j-3:j]]))
 rows.append(dict(total=num,selected=dict(got),null=exp,window=dict(window)))
assert rows==read('CONFIRM_VII.json')['rows']
print('PASS',sum(q['total'] for q in rows),len(samples),sum(q['null'] for q in rows),len(heads))
print(samples[:1])
if not Path('CANDIDATE_INDEX_VII.json').exists():
 with open('CANDIDATE_INDEX_VII.json','x') as f:json.dump(samples,f,indent=1)

