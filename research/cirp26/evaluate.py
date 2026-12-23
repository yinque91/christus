"""Read-only observer and locked primary analysis. Does not call the policy."""
from register import *
from collections import defaultdict,Counter
from statistics import mean,median
import zipfile
def diff(a,b):return mean(abs(x-y) for x,y in zip(a,b))
def run():
 verify()
 root=R/'formal';cfg=read(R/'protocol.json')
 per={};pairs={};candidates=[];cases=[];timing=[];counter=defaultdict(list)
 for seed in cfg['seeds']:
  info=read(root/f'{seed}.json')
  assert info['seal']==sha(R/'seal.json') and not info['llm'] and sha(root/info['file'])==info['sha256']
  timing.append(info['seconds']);entry=per[seed]={}
  with zipfile.ZipFile(root/info['file']) as z:
   assert not z.testzip()
   summary=json.loads(z.read('summary.json'));assert set(summary)==set(cfg['arms'])
   assert len(set(row['initial'] for row in summary.values()))==1
   for arm,data in summary.items():
    ts=data['tests'];es=data['events'];assert len(es)==8 and len(ts)==24
    if arm in 'BEJT':assert [x['action'] for x in es]==[x['action'] for x in summary['A']['events']]
    if arm=='E':assert data['initial']==data['params']
    score=lambda key='known',domains=(1,2,3):mean(x[key] for x in ts if x['domain'] in domains)
    entry[arm]=dict(known=score(),hidden=score('hidden'),old=score(domains=[-1]),same=score(domains=[0]),hold=score('hold'),
      gravity=score(domains=[1]),orbit=score(domains=[2]),occlusion=score(domains=[3]),cpu=data['cpu'],kept=sum(x['kept'] for x in es),choices=sum(x['options'] for x in es),waits=sum(x['action'][0]==0 for x in es))
    for kind,probe in data['probes'].items():
     full=probe['full']
     for cut,p in probe.items():
      if cut=='full':continue
      counter[arm+'_'+cut].append(dict(change=int(p['ix']!=full['ix']),attention=diff(p['attention'],full['attention']),prediction=diff(p['prediction'],full['prediction']),retrieval=int(p['retrieval']!=full['retrieval']),loss=p['loss']-full['loss']))
   for m in entry.values():m['gain_tick']=(entry['E']['known']-m['known'])/8
   for kind,pr in summary['A']['probes'].items():
    a=pr['full'];c=summary['C']['probes'][kind]['full']
    counter['A_vs_C_history'].append(dict(change=int(a['ix']!=c['ix']),prediction=diff(a['prediction'],c['prediction']),attention=diff(a['attention'],c['attention']),retrieval=int(a['retrieval']!=c['retrieval']),loss=a['loss']-c['loss']))
   for t,e in enumerate(summary['A']['events']):
    if not e['conflicts'] or t==7:continue
    # U may see a different history. Store both divergence and matched prefix flag.
    a=summary['A']['events'];u=summary['U']['events']
    same=all(a[j]['action']==u[j]['action'] for j in range(t+1))
    changed=a[t+1]['action']!=u[t+1]['action']
    cases.append(dict(seed=seed,t=t,matched=same,different=changed))
    if same and changed:
     candidates.append(dict(seed=seed,archive=info['file'],sha=info['sha256'],before=f'{seed}/A/{t}',next=f'{seed}/A/{t+1}',alternative=f'{seed}/U/{t+1}',state=f'A{t}.npz',after=f'A{t+2}.npz',conflicts=e['conflicts'],change=[a[t+1]['action'],u[t+1]['action']],interpretation='posterior path candidate only'))
 for arm in 'BCDEFUGJT':
  dx=[x['A']['known']-x[arm]['known'] for x in per.values()]
  n=sum(v!=0 for v in dx);wins=sum(v<0 for v in dx);p=min(1,2*tail(n,max(wins,n-wins)))
  pairs[arm]=dict(n=n,wins=wins,delta=mean(dx),median=median(dx),p=p,passed=(p<=.01 and wins>n/2 and mean(dx)<0) if arm in 'BCDEF' else None)
 def avg(rows):return {key:mean(x[key] for x in rows) for key in rows[0]}
 means={arm:avg([v[arm] for v in per.values()]) for arm in entry}
 cuts={k:dict(n=len(v),actions=sum(x['change'] for x in v),retrievals=sum(x['retrieval'] for x in v),effects=avg(v)) for k,v in counter.items()}
 report=dict(pairs=pairs,means=means,interventions=cuts,candidates=len(candidates),matched=sum(x['matched'] for x in cases),conflict=len(cases),seconds=sum(timing),superior=all(pairs[x]['passed'] for x in 'BCDEF'))
 write(R/'per_seed.json',per);write(R/'observer.json',dict(cases=cases,candidates=candidates,interventions=counter))
 write(R/'results.json',report)
 print(report['superior'],len(candidates),report['matched'])
if __name__=='__main__':run()

