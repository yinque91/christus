from base6 import *
from practice6 import domains,methods
def agency(events,arm,scope):
 sel=[r for r in events if (r['kind'] in ('G0','G1') if scope=='ambiguous' else r['kind'] in ('A','D') if scope=='matched' else len(r['kind'])==1) and (scope!='transfer' or r['domain']!=0)]
 y=np.array([r['kind'] in ('A','G1') for r in sel],float)
 ps=np.array([[v['p'] for v in r['runs'][arm]] for r in sel]);p=ps[:,-1];prior=ps[:,0]
 c=np.array([sum(v['cost'] for v in r['runs'][arm][1:]) for r in sel])
 e=np.array([sum(v['a']!=r['start'] for v in r['runs'][arm][1:]) for r in sel])
 ece=sum(abs(((p-y)*((p>=a/10)&(p<(a+1)/10))).mean()) for a in range(10))
 gain=np.log2(np.where(y==1,p/prior,(1-p)/(1-prior)))
 d=dict(brier=np.mean((p-y)**2),initial=np.mean((prior-y)**2),ece=ece,confidence=np.mean(abs(p-.5))+.5,bits=gain.mean(),cost=c.mean(),perCost=np.mean(gain/c),changed=e.mean(),high=np.mean(abs(p-.5)>=.4))
 if scope!='ambiguous':
  s=(p[y==1]>=.5).mean();o=(p[y==0]<.5).mean();d.update(selfRecall=s,externalRecall=o,balanced=(s+o)/2)
 return d
def regmetrics(reg):
 ref=reg['full']['rows'];out={}
 for a,h in reg.items():
  r=h['rows'];diff=lambda k:np.array([np.mean(abs(np.array(u[k])-v[k])) for u,v in zip(r,ref)])
  err=np.array([u['world_error'] for u in r]);err2=[u['error'] for u in r]
  out[a]=dict(attention=diff('attention').mean(),retrieval=(diff('retrieved')>0).mean(),candidates=(diff('candidates')>0).mean(),prediction=diff('pred').mean(),scores=diff('score').mean(),retention=(diff('methods')>0).mean(),choices=(diff('a')>0).mean(),free=sum(u.get('free',[0])[0]!=v.get('free',[0])[0] for u,v in zip(r,ref)),worldEarly=err[:6].mean(),worldLate=err[-6:].mean(),learning=err[:6].mean()-err[-6:].mean(),lateState=diff('after')[-6:].mean(),motion=np.mean(err2))
 return out
def prefmetrics(pref):
 out={}
 for stage in ('learn','position','icon','delay','reverse','zero'):
  a,b=[pref['groups'][g][stage] for g in ('3','4')]
  r=np.array([[e['key']==3 for e in x] for x in (a,b)])
  out[stage]=dict(a=r[0].mean(),b=r[1].mean(),effect=r[0].mean()-r[1].mean(),ties=np.mean([e['tie'] for e in a+b]),changed=np.mean(r[0]!=r[1]))
 return out
def structure(d):
 t=d['transfer'];z=d['training']['graph'];counts=len(z['nodes']);v={}
 for a in methods:
  v[a]={}
  for name in domains:
   h=t[name];c=h['curves'][a]
   v[a][name]=dict(zero=c[0],four=c[1],twelve=c[2],area=np.mean(c),flip=np.mean(np.array(h['choices'][a])!=h['choices']['full']))
  v[a]['mean']={k:np.mean([v[a][l][k] for l in domains[1:10]]) for k in v[a]['fresh']}
 summary=[]
 for j,node in enumerate(z['nodes']):
  wins=[name for name in domains[:-1] if t[name]['removeOne'][j]>t[name]['curves']['full'][0]+1e-8]
  calls=[name for name in domains[:-1] if np.count_nonzero(np.array(t[name]['calls'])[:,j])>=2]
  summary.append(dict(node=node,wins=wins,calls=calls,nested=max(node[:2])>=20,screen='fresh' in wins and len(set(wins)&{'transfer','noise','composition','delay','reversal'})>=2))
 return v,summary
def evaluate6(d):
 v,h=structure(d);r=d['agency']
 arms={a:{k:agency(r,a,k) for k in ('all','transfer','matched','ambiguous')} for a in r[0]['runs']}
 return dict(E08=arms,E09=dict(units=len(h),nested=sum(x['nested'] for x in h),screen=sum(x['screen'] for x in h),altered=np.mean([a['a']!=b['a'] for t in r for a,b in zip(t['runs']['A'][1:],t['runs']['minus'][1:])]),unaligned={k:d['transfer'][k]['unaligned'] for k in domains[1:3]+['scale']}),E10=v,E11=prefmetrics(d['preference']),E13=regmetrics(d['regulation']))
def effects(s):
 e=s['E08'];t=s['E10'];r=s['E13'];w=s['E11']
 return dict(active=e['B']['matched']['brier']-e['A']['matched']['brier'],units=t['removed']['mean']['zero']-t['full']['mean']['zero'],general=t['general']['mean']['area']-t['full']['mean']['area'],preference=(w['learn']['effect']-w['reverse']['effect'])/2,regulation=r['zero']['worldLate']-r['full']['worldLate'])

