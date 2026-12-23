from metrics6 import *
from math import comb
def stats(x):
 if isinstance(x[0],dict):return {k:stats([h[k] for h in x]) for k in x[0]}
 a=np.array(x,dtype=float);mu=a.mean();hw=2.04*a.std(ddof=1)/np.sqrt(len(a))
 return dict(mean=mu,ci95=[mu-hw,mu+hw])
def compare(x):
 r=stats(x);a=np.array(x);w=int(sum(a>0));l=int(sum(a<0));m=w+l
 p=min(1.,2*sum(comb(m,j) for j in range(min(w,l)+1))/2**m)
 return dict(**r,w=w,l=l,ties=32-m,p=p,positive=bool(p<=.05/6 and r['mean']>0))
def centers(doc):
 arms=doc['arms'];ref=arms['full']
 return {k:dict(brier=h['brier'],flips=np.mean(np.array(h['actions'])!=ref['actions']),bankChange=int(h['bank']!=ref['bank'])) for k,h in arms.items()}
def confirmation(c,h):
 losses=[];extra=[];passed=[]
 for a in c['scenes'].values():
  y=np.array(a['y']);losses.append({k:np.mean((y-v)**2) for k,v in a['pred'].items()})
  extra.append([np.mean((y-v)**2)-losses[-1]['full'] for v in a['deletes']])
 metrics={k:np.mean([r[k] for r in losses]) for k in losses[0]}
 for i,unit in enumerate(h):
  flips=[];gains=[]
  for r in c['records']:
   a,b=r['logs'][0],r['logs'][i+1];y=int(r['kind']=='A')
   flips.append(sum(u['a']!=v['a'] for u,v in zip(a,b)))
   gains.append((b[-1]['p']-y)**2-(a[-1]['p']-y)**2)
  ok=unit['screen'] and min(e[i] for e in extra)>0 and sum(flips)>0 and all(metrics['full']<metrics[k] for k in ['parameter','random','generic'])
  unit.update(confirmation=[e[i] for e in extra],actionChanges=sum(flips),BrierGain=np.mean(gains),passes=bool(ok),product=bool(ok and metrics['full']<metrics['product']))
  if ok:passed.append(i)
 return dict(loss=metrics,passed=len(passed),robust=sum(i['product'] for i in h),any=int(bool(passed)),episodeGain=np.mean([x['BrierGain'] for x in h]) if h else 0),h
def main():
 reg=verify('PROTOCOL_VI.json');cs=verify('centers_protocol6.json')['seeds'];verify('challenge_protocol6.json')
 vals=[];pri=[];nodes=[];indexes=[];ch=[]
 for n,j in zip(reg['seeds'],cs):
  assert pairid(n)==pairid(j)
  d=get('main',n);s=evaluate6(d);v,h=structure(d)
  gain=effects(s);s['E12']=centers(get('centers',j))
  gain['K']=s['E12']['noK']['brier']-s['E12']['full']['brier']
  u,h=confirmation(get('challenge',n),h);ch.append(u)
  vals.append(s);pri.append(gain);nodes.append(h)
  seq=Counter(tuple(e['a'] for e in r['runs']['A'][1:]) for r in d['agency'])
  first=next((i for i,r in enumerate(d['agency']) if r['runs']['A'][0]['a']!=r['runs']['A'][1]['a']),None)
  indexes.append(dict(n=n,parent=pairid(n),first=first,sequences={str(k):v for k,v in seq.items()},admitted=[i for i,m in enumerate(h) if m['passes']],firstGraph=d['training']['graph']['trace'][0]['node'],source=f'raw6/main-{n}.gz',actionStudy=f'raw6/challenge-{n}.gz',center=j))
 endpoints={k:compare([r[k] for r in pri]) for k in pri[0]}
 print(json.dumps(endpoints,default=lambda a:a.tolist(),indent=1))
 result=dict(primary=endpoints,bySeed=pri,seeds=reg['seeds'],ci='seed based t intervals 95%, unadjusted descriptive; sign p two-sided, threshold .05/6',challenge=stats(ch),phase='VI',llm=0)
 put('RESULTS_VI.json',result)
 for key,name in zip(['E08','E09','E10','E11','E12','E13'],['CAUSAL_IDENTIFICATION','STRUCTURE_FORMATION','TRANSFER','PREFERENCE','CORE_AUDIT','STATE']):
  rows=[x[key] for x in vals];out=dict(summary=stats(rows),seeds=cs if key=='E12' else reg['seeds'],rows=rows)
  if key=='E09':out.update(nodes=nodes,confirmation=ch)
  put(name+'_VI.json',out)
 put('NOVELTY_VI.json',dict(index=indexes,strict=False,origins='inherited policy, engineered query score, learned data partitions. No open-ended new primitive/goal detection.',evidence='Per seed indexed traces, parent ZIP, intervention tests, frozen code and deterministic raw image regeneration'))
if __name__=='__main__':main()
