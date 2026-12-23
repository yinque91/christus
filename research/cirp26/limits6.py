from analyze6 import *
from collections import Counter
def pair(name,key):
 a=read(name+'_VI.json')['rows']
 return compare([key(r) for r in a])
def extra():
 g=read('STRUCTURE_FORMATION_VI.json')
 c=Counter();events=[];pairs=[];sel=[];errs=[];stats1=[]
 for n,units in zip(g['seeds'],g['nodes']):
  h=get('main',n);active=[r for r in h['agency'] if r['kind'] in ('A','D')]
  angles=[]
  for r in active:
   row=r['runs']['A']
   c[tuple(u['a'] for u in row[1:])]+=1
   angles.append([row[0]['a'] in [u['a'] for u in row[1:]],len(set(u['a'] for u in row[1:])),row[0]['a']==row[1]['a']])
  pairs.append(dict(revisit=np.mean(np.array(angles)[:,0]),distinct=np.mean(np.array(angles)[:,1]),firstRepeat=np.mean(np.array(angles)[:,2])))
  reg=h['regulation']
  flips=np.array([i['a']!=j['a'] for i,j in zip(reg['full']['rows'],reg['zero']['rows'])])
  gaps=[]
  for row in reg['full']['rows']:
   a=sorted(row['score']);gaps.append(a[-1]-a[-2])
  gs=np.array(gaps)
  stats1.append(dict(tiny=np.mean(gs<1e-9),flips=int(flips.sum()),near=int(np.sum(gs[flips]<1.e-9)),max=float(max(gs[flips],default=0))))
  for j,u in enumerate(units):
   if u['passes']:sel.append(dict(n=n,unit=j,**u))
 low=sum(u['BrierGain']<0 for u in sel);high=sum(u['BrierGain']>0 for u in sel)
 return dict(choices=stats(pairs),sequences=len(c),most=c.most_common(3),ties=stats1,near=sum(a['near'] for a in stats1),flips=sum(a['flips'] for a in stats1),gains=[low,high,len(sel)-low-high],nested=sum(a['nested'] for a in sel),
  countBaseline=pair('CAUSAL_IDENTIFICATION',lambda r:r['D']['matched']['brier']-r['A']['matched']['brier']),
  transition=pair('STATE',lambda r:r['unlearned']['worldLate']-r['full']['worldLate']),
  swap=pair('STATE',lambda r:r['swap']['worldLate']-r['full']['worldLate']),
  perm=pair('STATE',lambda r:r['perm']['worldLate']-r['full']['worldLate']),
  product=compare([r['loss']['product']-r['loss']['full'] for r in g['confirmation']]),
  generic=compare([r['loss']['generic']-r['loss']['full'] for r in g['confirmation']]),
  cognitive=pair('CORE_AUDIT',lambda r:r['freezeCore']['brier']-r['full']['brier']))
if __name__=='__main__':
 r=extra();put('LIMITS_VI.json',r);r.pop('ties');print(json.dumps(r,default=lambda a:a.tolist()))
