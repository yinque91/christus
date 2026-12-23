"""Independent arithmetic verification. No subject imports. No write access required."""
from pathlib import Path
import json,hashlib,math,statistics as st,gzip
from itertools import chain
def load(f):return json.loads(Path(f).read_bytes())
def digest(f):
 with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def raw(k,n):
 f=Path(f'raw6/{k}-{n}.gz');index=load(f.with_suffix('.idx'));assert not index['llm'] and digest(f)==index['sha']
 with gzip.open(f) as z:return json.load(z)
def mse(y,p):
 assert len(y)==len(p)
 return st.mean((a-b)**2 for row,v in zip(y,p) for a,b in zip(row,v))
def predict(graph,x):
 z=[(a-b)/s for a,b,s in zip(x,graph['mu'],graph['scale'])]
 for i,j,t,u in graph['nodes']:z.append((z[i]>t)*(2*(z[j]>u)-1))
 return [sum(a*b[q] for a,b in zip(z,graph['coef']['full'])) for q in range(2)]
def main():
 protocol=load('PROTOCOL_VI.json');target=load('RESULTS_VI.json');errors=[];count=0;cases=0
 for i,n in enumerate(protocol['seeds']):
  d=raw('main',n);c=raw('centers',protocol['center']['seeds'][i]);more=raw('challenge',n)
  y=[q['role'] for q in c['held'] if q['kind']!='C']
  def center(k):
   p=[a['evidence'][-1]['p'] for a,t in zip(c['arms'][k]['rows'][8:],c['held']) if t['kind']!='C']
   return st.mean((u-v)**2 for u,v in zip(p,y))
  def score(k):
   return st.mean((int(q['kind']=='A')-q['runs'][k][-1]['p'])**2 for q in d['agency'] if q['kind'] in ('A','D'))
  for r in d['agency']:
   for a,rows in r['runs'].items():
    p=.5
    for e in rows:
     sq=[sum((v-u)**2 for v,u in zip(h,e['y'])) for h in e['hyp']]
     if a not in ('E','F'):
      odds=p/(1-p)*math.sqrt((4+sq[1])/(4+sq[0]))
      p=odds/(1+odds)
     errors.append(abs(p-e['p']));cases+=1
    if a=='C':assert [e['a'] for e in rows]==[e['a'] for e in r['runs']['A']]
  g=d['training']['graph'];diff=[];area=[]
  for name,h in d['transfer'].items():
   assert h['pred']['full']==h['pred']['restored']
   if name=='interference':continue
   for x,q in zip(h['inputs'][36:],h['pred']['full']):
    errors.append(max(abs(u-v) for u,v in zip(predict(g,x),q)));count+=1
   if name=='fresh':continue
   diff.append(mse(h['truth'][36:],h['pred']['removed'])-mse(h['truth'][36:],h['pred']['full']))
   area.append(st.mean(h['curves']['general'])-st.mean(h['curves']['full']))
  for r in more['scenes'].values():
   for x,q in zip(r['x'],r['pred']['full']):
    errors.append(max(abs(u-v) for u,v in zip(predict(g,x),q)));count+=1
  def preference(s):
   a,b=d['preference']['groups'].values()
   return st.mean(int(u['key']==3)-int(v['key']==3) for u,v in zip(a[s],b[s]))
  def world(a):return st.mean(r['world_error'] for r in d['regulation'][a]['rows'][-6:])
  delta=dict(active=score('B')-score('A'),units=st.mean(diff),general=st.mean(area),K=center('noK')-center('full'),preference=(preference('learn')-preference('reverse'))/2,regulation=world('zero')-world('full'))
  for k,t in delta.items():errors.append(abs(t-target['bySeed'][i][k]))
 for k,r in target['primary'].items():
  x=[row[k] for row in target['bySeed']];nz=[v for v in x if v];wins=sum(v>0 for v in x);m=len(nz)
  p=min(1.,sum(math.comb(m,i) for i in range(m+1) if abs(2*i-m)>=abs(2*wins-m))/2**m)
  errors.extend([abs(st.mean(x)-r['mean']),abs(p-r['p'])])
 assert max(errors)<1e-8
 print('PASS 32 pairs; six primary summaries; event posteriors',cases,'graph forecasts',count,'max absolute discrepancy',max(errors))
if __name__=='__main__':main()
