from freeze2 import *
import zipfile,math
from collections import Counter
from statistics import mean
def main():
 stats={a:Counter() for a in 'ACIH'};policies=[];occ=Counter()
 for seed in xs(R/'design2.json')['seeds']:
  f=R/'paired2'/xs(R/f'paired2/{seed}.json')['file']
  with zipfile.ZipFile(f) as z:
   probe={k:json.loads(z.read(f'probes/{k}.json')) for k in range(1,4)}
   for pol in ('A','C'):
    tests=json.loads(z.read(f'{pol}/exam48.json'))['records']
    for kind,j,preds in tests:
     if not kind:continue
     obj=probe[kind][j]['truth']
     for arm in ('AHI' if pol=='A' else 'C'):
      p=preds[arm][0]
      for i in range(1,5):
       act=math.hypot(*obj['effects'][i])>math.hypot(*obj['free'])
       guess=math.dist(p[i],p[0])>math.hypot(*p[0])
       stats[arm]['TP' if act and guess else 'FN' if act else 'FP' if guess else 'TN']+=1
   x=json.loads(z.read('results.json'))
   for arm in 'AC':
    cs=Counter(a[0] for a in x[arm]['training']);policies.append([seed,arm,dict(cs)])
    occ[arm]+=len(cs)==5
 summary={}
 for k,c in stats.items():
  recall=c['TP']/(c['TP']+c['FN']);specific=c['TN']/(c['TN']+c['FP'])
  summary[k]=dict(confusion=c,recall=recall,specific=specific,balanced=(recall+specific)/2)
 print(summary,occ)
 dump('balance.json',dict(summary=summary,coverage=occ,actions=policies))
if __name__=='__main__':main()


