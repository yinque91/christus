from freeze2 import *
from metrics2 import sign
from collections import Counter
from statistics import mean
import zipfile
def flatten(sets,label):
 x=[k[label] for k in sets]
 row={k:mean(r[k] for r in x[1:]) for k in x[0]}
 row['rmse']=row['effect2']**.5
 row['known']=x[0]['rmse']
 for i in [1,2,3]:row['domain'+str(i)]=x[i]['rmse']
 return row
def main():
 verify();cfg=xs(R/'design2.json');table={};archive=R/'paired2';metrics=[];timing=[];candidates=[]
 for seed in cfg['seeds']:
  uid=str(seed);info=xs(archive/(uid+'.json'));path=archive/info['file']
  assert hashfile(path)==info['sha'] and info['seal']==hashfile(R/'seal2.json') and not info['llm']
  timing.append(info['seconds']);rows=table[uid]={}
  with zipfile.ZipFile(path) as z:
   assert z.testzip() is None
   raw=json.loads(z.read('results.json'))
   for arm in [*'ABCDEFGHI','no_archive','no_credit','crosswire']:
    source=raw.get(arm,raw['A'])
    pre,post=(source['results'][str(j)] for j in cfg['at'])
    first=flatten(pre['domains'],arm);final=flatten(post['domains'],arm)
    rows[arm]=dict(**final,pre=first['rmse'],gain=first['rmse']-final['rmse'],before_same=first['known'],
       old12=mean(pre['old']) if arm in raw else None,old48=mean(post['old']) if arm in raw else None,
       cpu=source['cpu'] if arm in raw else None)
   a=raw['A']['training']
   for t,k in enumerate(a[:-1]):
    if k[3] and t>=10:
     nxt=a[t+1]
     candidates.append(dict(seed=seed,t=t,path=info['file'],checkpoint='base' if t<12 else 'A/ck12',prior='A/'+str(t),response='A/'+str(t+1),posterior_choice=nxt[1],equal_prior_choice=nxt[2],top_before=k[4:6],top_after=nxt[4:6],changed=nxt[1]!=nxt[2]))
   act=Counter(k[0] for k in a);last=json.loads(z.read('A/exam48.json'))
   cuts=Counter(k[2] for k in last['choice_cuts'] if k[0]>0 and k[3])
   metrics.append(dict(seed=seed,choices=act,cuts=cuts,final_top=a[-1][4:6],unique=len(act),revisions=sum(a[i][4:6]!=a[i-1][4:6] for i in range(11,48))))
 a=[v['A']['rmse'] for v in table.values()]
 stats={arm:sign(a,[v[arm]['rmse'] for v in table.values()]) for arm in 'BCDEFGHI'}
 summary={arm:{k:mean(v[arm][k] for v in table.values()) for k in rows[arm] if rows[arm][k]!=None} for arm in rows}
 supports=all(stats[k]['pass_test'] for k in 'BDFGHI') and all(summary['A']['domain'+str(i)]<summary['H']['domain'+str(i)] for i in (1,2,3)) and summary['A']['gain']>0
 out=dict(means=summary,comparisons=stats,eligible=supports,additional_long_memory=stats['E']['pass_test'],active=stats['C']['pass_test'],conflicts=len(candidates),next_change=sum(x['changed'] for x in candidates),cuts=sum((x['cuts'] for x in metrics),Counter()),top=Counter(str(x['final_top']) for x in metrics),seconds=sum(timing),n=len(table))
 dump('paired_scores.json',table);dump('candidates.json',dict(trace=candidates,profiles=metrics));dump('outcomes.json',out)
 print('Eligibility',supports)
 for k,v in summary.items():print(k,*(round(v[n],4) for n in ['rmse','pre','direction','attribution','interference','moving']),stats.get(k,{}).get('wins'))
if __name__=='__main__':main()

