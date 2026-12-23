from run7 import *
from math import comb
def stat(x):
 if isinstance(x[0],dict):return {k:stat([r[k] for r in x]) for k in x[0]}
 v=np.asarray(x,dtype=float);mu=v.mean();b=2.04*v.std(ddof=1)/np.sqrt(len(v))
 return dict(mean=mu,ci=[mu-b,mu+b])
def sign(x):
 x=np.array(x);w=int(sum(x>0));l=int(sum(x<0));tot=w+l
 p=min(1,2*sum(comb(tot,k) for k in range(min(w,l)+1))/2**tot)
 return dict(**stat(x),wins=w,losses=l,ties=len(x)-tot,p=p,supported=bool(p<=.05/6 and np.mean(x)>0))
def secondary(s):
 m=s['E17'];a=s['E15'];c=s['E19'];b=s['E16']
 return dict(planner=m['full']['bits']-m['planner']['bits'],curiosity=m['full']['bits']-m['fixed']['bits'],history=m['full']['bits']-m['noHistory']['bits'],fullVsRandom=a['random']['shift']['hidden']-a['full']['shift']['hidden'],fullVsRemove=a['remove']['shift']['hidden']-a['full']['shift']['hidden'],fullVsOnline=a['linear']['shift']['hidden']-a['full']['shift']['hidden'],preserve=a['full']['shift']['old']-a['frozen']['shift']['old'],unknown=b['1']['flag']-b['0']['flag'],returnA=c['full']['returnA'],returnB=c['full']['returnB'])
def monitor(n,d):
 records={}
 for case,scene in d['E15'].items():
  s=scene['arms']['full'];log=s['log']
  if s['state']['changes'] and 'switch' not in records:
   j=s['state']['changes'][0][0]-1;records['switch']=[case,j,s['state']['changes'][0]]
  if s['state']['links'] and 'link' not in records:records['link']=[case,s['state']['links'][0]]
  for j,row0 in enumerate(log[:-1]):
   if row0['error']<1 and row0['a']!=log[j+1]['a'] and 'afterSuccess' not in records:records['afterSuccess']=[case,j,row0['error']]
 for k,v in d['E16'].items():
  for j,r in enumerate(v):
   if abs(r['models'][0]-r['models'][1])<.04 and all((np.array(r['models'])>.5)!=r['y']) and 'wrongConsensus' not in records:records['wrongConsensus']=[k,j,r['missing']]
 for j,v in enumerate(d['E17']):
  for k,r in enumerate(v['paths']['full']):
   if r['ix']!=r['cuts']['hypotheses'][0] and 'beliefAction' not in records:records['beliefAction']=[j,k,r['ix'],r['cuts']['hypotheses'][0]]
 return dict(seed=n,parent=pid(n),events=records,trace=read(dst/f'study-{n}.idx'),original=f'raw6/main-{pid(n)}.gz',checkpoint=f'raw6/pixels-{pid(n)}.zip',core=read(dst/f'core-{141024+n%32}.idx'),llm=0)
def audit14():
 cfg=verify7('core_protocol7.json');v=[]
 for n in cfg['seeds']:
  d=fetch('core',n);r=metric14(d)
  for k,arm in d.items():
   r[k]['port']=np.mean([np.mean(abs(np.array(a['core'])-b['core'])) for a,b in zip(arm['rows'],d['A']['rows'])])
   r[k]['state']=np.mean([np.mean(abs(np.array(a['z'])-b['z'])) for a,b in zip(arm['rows'],d['A']['rows'])])
  v.append(r)
 return dict(seeds=cfg['seeds'],rows=v,summary=stat(v))
def analyze():
 cfg=verify7('PROTOCOL_VII.json');core=audit14();v=[];delta=[];sec=[];nov=[];items=[]
 for i,n in enumerate(cfg['seeds']):
  gate();d=fetch('study',n);s=scores(d);k=core['rows'][i]
  assert pid(n)==pid(core['seeds'][i])
  delta.append(dict(E14=k['C']['test']-k['A']['test'],**contrasts(s)));v.append(s)
  sec.append(secondary(s));nov.append(monitor(n,d))
  items.extend([dict(source=n,**u) for u in d['E18']['nodes']])
 assert len(items)==40
 results=dict(seeds=cfg['seeds'],primary={k:sign([a[k] for a in delta]) for k in delta[0]},rows=delta,diagnostic={k:sign([a[k] for a in sec]) for k in sec[0]},replay=stat([r['replay'] for r in v]),protocol=sha(root/'PROTOCOL_VII.json'),llm=0)
 print(results['primary'])
 put('RESULTS_VII.json',results);put('CORE_DEPENDENCY_VII.json',core)
 for idx,name in enumerate(['BELIEF_REVISION','MODEL_INADEQUACY','ACTIVE_EXPERIMENT','STRUCTURE_TRANSFER','CONTINUAL_LEARNING'],15):
  rows=[a[f'E{idx}'] for a in v];out=dict(seeds=cfg['seeds'],summary=stat(rows),rows=rows)
  if idx==18:out.update(dossiers=items,L3=False,scope='actual same-identity branch transplant, no independent identity; node use from graph lineage, old chronological first runtime unavailable')
  put(name+'_VII.json',out)
 put('NOVELTY_VII.json',dict(events=nov,confirmed=False,scope='candidate events only; reconstruction uses pre-event replay from referenced snapshots, no concurrent observation/production inference. E15-E19 do not run communication, initial core fixed.'))
if __name__=='__main__':analyze()
