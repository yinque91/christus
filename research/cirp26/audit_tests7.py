"""Separate provenance-aware checks; prior failed full-record equality kept intact."""
from analyze7 import *
def main():
 nsteps=0;items=[];extra=0;count=0
 for n in verify7('PROTOCOL_VII.json')['seeds']:
  doc=fetch('study',n)
  for episode in doc['E17']:
   for u,v in zip(episode['paths']['full'],episode['paths']['noCore'],strict=True):
    assert set(u)==set(v)
    assert len(u['cuts'])==4 and len(v['cuts'])==0
    assert {k:x for k,x in u.items() if k!='cuts'}=={k:x for k,x in v.items() if k!='cuts'}
    nsteps+=1;extra+=len(u['cuts'])
  assert [q['state']['t'] for q in doc['E19']['full']['phases']]==list(range(48,289,48))
  for h in doc['E15'].values():
   assert h['arms']['full']['log']==h['arms']['passive']['log']
   count+=len(h['arms']['full']['log'])
  f=doc['E16']['1'];idx=[i for i,u in enumerate(f) if abs(u['models'][0]-u['models'][1])<.04 and all((np.array(u['models'])>.5)!=u['y'])]
  assert idx
  items.append(dict(seed=n,priorHits=len(idx),initialWrong=float(f[idx[0]]['missing']),lateMissing=np.mean([f[i]['missing'] for i in idx[-5:]]),uniformGap=loss(np.array([r['p'] for r in f]),np.array([r['y'] for r in f]))-.25))
 print('initial record equality failure retained. Unmatched diagnostic entries:',extra,'matched behavioral records:',nsteps,'continuous arms',len(items),'passive paired actions',count)
 put('FOLLOWUP_CHECKS_VII.json',dict(summary=stat([{k:x for k,x in a.items() if k!='seed'} for a in items]),rows=items,behavior=nsteps,additionalFields=extra,passive=count))
if __name__=='__main__':main()
