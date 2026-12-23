import experimentXII
from restXII import *
from scoreXI import reduce11
def group(row):
 z={}
 for k in ['active','conservative','swap','projection','globalMean','shuffled','random','wait']:
  s=row['runs'][k];ix=s['ix']
  idx=[row['permutation'][j] if j>=0 and k=='shuffled' else j for j in ix]
  hist=[j for j in idx if j>=0]
  first=next((j for j,x in enumerate(ix) if x>=0),len(ix))
  z[k]=dict(initiates=int(first==0),delayed=int(0<first<len(ix)),none=int(not hist),always=int(len(hist)==len(ix)),waitThenResume=int(any(v<0 and w>=0 for v,w in zip(ix,ix[1:]))),restAfterWork=int(any(v>=0 and w<0 for v,w in zip(ix,ix[1:]))),returnOld=int(any(x>=0 and j and x!=idx[j-1] and x in idx[:j-1] for j,x in enumerate(idx))),early=sum(j<184 for j in hist),unique=len(set(hist)),repeat=len(hist)-len(set(hist)),match=sum(a==b for a,b in zip(idx,row['runs']['active']['ix'])))
 return z
def dynamic(row):
 u=np.array(row['u']);l=np.array(row['l'])
 P=np.linalg.inv(3*np.eye(24)+u.T@u)
 class R0:pass
 r=R0();r.P=P;r.W=np.array(row['runs']['active']['W'][0])
 modes={}
 for k,cls in [('active',Recall),('conservative',Robust)]:
  run=row['runs'][k];dec=run['ix'];obs=[];a=cls(u,l,r)
  for j,x in enumerate(dec):
   a.x=np.array(run['logs'][j]['cue']);a.W=np.array(run['W'][j])
   y=a.x.copy();before=a.W.copy()
   original=a.tick()
   assert original['index']==x and np.max(abs(a.W-run['W'][j+1]))<1e-10
   a.x=u[-1];a.W=before.copy();frozenCue=a.tick()['index']
   a.x=y;a.W=r.W.copy();frozenWeight=a.tick()['index']
   obs.append(dict(t=j,selected=x,fixedCue=frozenCue,fixedWeights=frozenWeight))
  modes[k]=dict(records=obs,changedCue=sum(v['selected']!=v['fixedCue'] for v in obs),changedWeights=sum(v['selected']!=v['fixedWeights'] for v in obs))
 return modes
if __name__=='__main__':
 rows=[];recalc=[]
 for n in read('PROTOCOL_XII.json')['parents']:
  q=load12('quiet',n)
  for i,r in enumerate(q['rows']):
   rows.append(group(r));recalc.append(dict(n=n,i=i,**dynamic(r)))
 totals={k:{j:sum(z[k][j] for z in rows) for j in rows[0][k]} for k in rows[0]}
 print(totals['active'],totals['conservative'])
 put('DYNAMICS_XII.json',dict(totals=totals,rows=rows,recalc=recalc))

