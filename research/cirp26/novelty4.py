from channels4 import *
from methods4 import length
from analysis4 import forest
from collections import Counter
def main():
 r=read4(DEST/'results4.json');signatures=read4(DEST/'independent4.json')['programs']
 rows=[];pool=Counter();helped=Counter();failed=Counter()
 for branch in r['branches']:
  n=branch['seed'];q=read4(DEST/'evaluation4'/f'{n}.json')['ablations']
  with source4(n) as z:
   trees=loadz(z,'arms/A/final')['bank'];v=loadz(z,'arms/A/discovery')
   first=loadz(z,'arms/A/test')
  bytree={str(t['tree']):t['delta'] for t in q['individual']}
  novel=set();prior=set()
  for t in trees:
   signature=signatures[str(t)]
   if str(t) not in bytree:continue
   k=signature['signature'];pool[k]+=1
   if branch['eligible'] and bytree[str(t)]>1.e-10:
    if signature['old_prediction']:prior.add(k)
    elif not signature['leaf']:novel.add(k);helped[k]+=1
   if bytree[str(t)]< -1.e-10:failed[k]+=1
  rows.append(dict(seed=n,novel=sorted(novel),rederived=sorted(prior),bank=trees,
      stage=[d['retained'] for d in v],single=bytree,full=q['full']['Brier'],without=q['without']['Brier']))
 result=dict(novel_branches=sum(bool(r['novel']) for r in rows),novel_occurrences=sum(len(r['novel']) for r in rows),
   distinct_helpful=len(helped),all_distinct=len(pool),old_supported=sum(bool(r['rederived']) for r in rows),harmful=sum(failed.values()),total=sum(pool.values()))
 print(result)
 print([x for x in rows if x['novel']][:1])
 write4(DEST/'novelty4.json',dict(summary=result,rows=rows,pool=pool,helped=helped,harmful=failed))
if __name__=='__main__':main()

