from checkX import *
from statistics import fmean
import zipfile
def trial(n):
 f=load('follow',n);hist=[]
 for i in range(3):
  with zipfile.ZipFile(f'phaseX/{n}-{i}.zip') as z:b=json.loads(z.read('bank'))
  hist.append(([list(x) for x in b['x']],b['act'],b['cut']))
 vals=[]
 for block in zip(*[v['native'] for v in f['rows']]):
  a=[v['a'] for v in block]
  for i,v in enumerate(block):
   def vote(r):
    q=[r[j] for j in a]
    return int(q[i]==max(q))/q.count(max(q))
   def size(h):
    x,act,cut=h
    idx=[j for j,u in enumerate(x) if (u[2]>cut[2])==(v['x'][2]>cut[2])]
    return [-sum(act[j]==k for j in idx) for k in range(5)]
   vals.append([vote(v['old']),vote(v['actPred']),vote(size(hist[i])),vote(size(hist[(i+1)%3])),float(v['actPred'].index(max(v['actPred']))==a[i])])
  for (x,m,_),v in zip(hist,block):x.append(v['x']);m.append(v['a'])
 r=dict(zip(['old','actPred','simple','peerCounts','actPredHit'],map(fmean,zip(*vals))))
 for k in ['native','scalar','mean','donor']:
  r[k]=fmean(mse(v['pred'],v['y']) for h in f['rows'] for v in h[k])
 for k in ('old','actPred','actPredHit','native','scalar','mean','donor'):assert abs(r[k]-f['metrics'][k])<1e-12
 return r
if __name__=='__main__':
 rows=[trial(n) for n in read9('PROTOCOL_X.json')['parents']]
 for r in rows:r['delta']=r['actPred']-r['simple']
 stats={}
 for k in rows[0]:
  a=[v[k] for v in rows];m=fmean(a);h=2.04*st.stdev(a)/len(a)**.5
  stats[k]=[m,m-h,m+h]
 print(stats)
 if '--save' in sys.argv:
  with open('COUNTS_X.json','x') as f:json.dump(dict(rows=rows,meanAndCI=stats),f,indent=1)

