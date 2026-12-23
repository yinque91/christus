from docs14 import *
def inspect():
 rows=[];modes=load('PROTOCOL_XIV.json')['arms'];questions={(x['n'],x['i']) for x in load('AUDIT_XIV.json')['questions']}
 for path in sorted(Path('evaluation14').glob('*.gz')):
  rec=gz(path);n,i=[rec['summary'][k] for k in ('n','i')]
  a=rec['summary']['arms'];v=rec['measures']['full'];r=gz(Path('runs14')/path.name)
  ev=r['full']['events'];nl=r['noLink']['events'];contrast=[]
  for t,(e,b) in enumerate(zip(ev,nl)):
   if e[:2]!=b[:2]:
    contrast=[t,e[:4],b[:4]];break
  new={e[3]['id'] for e in ev if e[3] and e[3]['id']>0}
  acquired={k for t,k,*_ in v['bridge']}
  decisions={k:[a[k]['final']['different'],a[k]['final']['requestDiff'],a[k]['60']['loss'],a[k]['60']['practice'],a[k]['final']['linked']] for k in modes}
  rows.append(dict(n=n,i=i,inherited=(n,i) in questions,new=len(new),connected=len(acquired&new),first=contrast,bridge=v['bridge'],ratings=v['expected'],src=v['sources'],decisions=decisions,start=v['loss'][0],finish=v['loss'][-1],ops=Counter(x[0] for x in ev),learned=sum(bool(x[6]) for x in ev),closed=sum(x[0]=='RELEASE' for x in ev),strategy=[dict(Counter(e[0] for e in ev[b:t])) for b,t in [(0,12),(12,30),(30,60)]]))
 with open('DETAIL_XIV.json','x') as f:json.dump(rows,f)
 print('branches',*[sum(bool(r[k]) for r in rows) for k in ('new','connected','bridge','first','learned','closed')])
 print('practice improved worse',sum(r['decisions']['full'][3]>0 for r in rows),sum(r['finish']<r['start']-1e-12 for r in rows),sum(r['finish']>r['start']+1e-12 for r in rows))
 for k in ['noLink','noEval','noSource','swap','noRecord','noFeedback','freeze','noLong']:
  print(k,*[sum(r['decisions'][k][i]>0 for r in rows) for i in [0,1]],sum(r['decisions'][k][3] for r in rows))
 print('old',[(r['n'],r['i'],r['decisions']['full'][3:],r['decisions']['noLink'][3:],r['ops']) for r in rows if r['inherited']])
 print('first',[(r['n'],r['i'],r['first'][0],r['first'][1][:2],r['first'][2][:2]) for r in rows if r['first']])
if __name__=='__main__':inspect()
