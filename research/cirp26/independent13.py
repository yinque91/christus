"""Independent reconstruction from raw serialized data only. Standard library."""
from pathlib import Path
import json,gzip,math,statistics as st
def get(k):return json.load(gzip.open(k))
def methods(W,hist):
 wt=list(zip(*W))
 return [min(range(3),key=lambda j:math.fsum(a*b for a,b in zip(u,wt[j]))) for u,l in hist]
def delayed(events):
 count=0;last={}
 for t,(name,k,*_) in enumerate(events):
  if name in ['RECALL','REEVALUATE']:
   count+=int(k in last and t-last[k]>=32);last[k]=t
 return count
def estimate(x):
 def losses(row):
  for pred,true in zip(row['pred'][row['k']],row['y']):
   d=st.mean((a-b)**2 for a,b in zip(pred,true))
   yield d/(1+d)
 return st.mean(d for row in x['after'] for d in losses(row))
def main():
 results=json.load(open('RESULTS_XIII.json'));allrows=[]
 for n in range(161000,161032):
  x=get(f'phaseXI/{n}.gz')['branches'];y=get(f'phaseXII/wake-{n}.gz')['trials']
  r=get(f'traces13/rest-{n}.gz')['logs'];v=get(f'traces13/probe-{n}.gz')
  rows=[]
  for i,z in enumerate(r):
   w=y[i]['live']['active']
   hist=x[i]['training']+[(d['u'],d['loss']) for d in x[i]['arms']['full']['rows']+w['rows']]
   assert len(hist)==244
   base=methods(w['router']['W'],hist)
   def measure(k):
    log=z[k]['events'];a=[e[0] not in ('REST','PAUSE') for e in log];assert len(a)==192
    j=methods(z[k]['W'],hist)
    return [st.mean(a),sum(b and not c for c,b in zip(a,a[1:])),sum(b!=c for b,c in zip(j,base)),st.mean(l[t] for (_,l),t in zip(hist,j)),delayed(log)]
   A,B,I,E,F=map(measure,'ABIEF')
   rows.append([A[0]-B[0],A[1]-B[1],A[2]-I[2],E[3]-A[3],A[4]-F[4],estimate(v[i]['random'])-estimate(v[i]['own']) if v[i] else 0])
  allrows.append(list(map(st.mean,zip(*rows))))
 gap=max(abs(x-y) for a,b in zip(allrows,results['contrasts']) for x,y in zip(a,b))
 assert gap<1e-12
 for a,b in zip(zip(*allrows),results['primary']):
  w=sum(x>1e-12 for x in a);l=sum(x< -1e-12 for x in a)
  p=min(1,12*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
  assert p==b['p'] and abs(st.mean(a)-b['mean'])<1e-12
 print('max deviation',gap)
 with open('INDEPENDENT_XIII.json','x') as f:json.dump(dict(delta=gap,paired=allrows),f)
if __name__=='__main__':main()
