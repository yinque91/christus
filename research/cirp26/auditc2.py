import math,zipfile,statistics
from collections import Counter
from lock3 import *
def main():
 folder=R/'agency3';cm=Counter();allx=[];detail=[];scores=[[] for _ in range(5)]
 assert digest3(R/'agency3.py')==read3(folder/'protocol.json')['script']
 for seed in read3(R/'design3.json')['seeds']:
  info=read3(folder/f'{seed}.json');p=folder/info['file'];assert digest3(p)==info['sha'] and not info['llm']
  with zipfile.ZipFile(p) as z:
   part=Counter()
   for probe in json.loads(z.read('wind/test.json')):
    t=probe['truth'];q=probe['pred']
    for k in range(1,5):
     yes=math.hypot(*t['effects'][k])>math.hypot(*t['free'])
     pred=math.dist(q[k],q[0])>math.hypot(*q[0])
     part[('T' if pred==yes else 'F')+('P' if pred else 'N')]+=1
   cm.update(part)
   good=.5*(part['TP']/(part['TP']+part['FN'])+part['TN']/(part['TN']+part['FP']))
   allx.append(good);detail.append([seed,part,good])
   tests=json.loads(z.read('agency.json'))
   for j,x in enumerate(tests):
    if not j%5:
     assert all(x[key]==tests[j+1][key] for key in ['pair','issued','post','score'])
    scores[j%5].append(x['score'])
 balanced=.5*(cm['TP']/(cm['TP']+cm['FN'])+cm['TN']/(cm['TN']+cm['FP']))
 a=statistics.mean(allx)
 result=dict(replicated=a>.80 and abs(a-.91207)<=.05,seed_mean=a,pooled=balanced,confusion=cm,
  cases=[dict(n=len(y),self_mean=statistics.mean(y),self_count=sum(v>.5 for v in y),ties=sum(v==.5 for v in y)) for y in scores])
 print(result);write3('c2_result.json',dict(summary=result,detail=detail))
if __name__=='__main__':main()

