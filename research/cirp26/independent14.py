"""Independent outcome reconstruction, no calls to the learner or its scorer."""
import gzip,json,math,statistics as st
from pathlib import Path
def load(p):return json.loads(Path(p).read_bytes())
def gz(p):return json.load(gzip.open(p))
def losses(rows):
 for u,l,preds,y in rows:
  def err(pred):
   for a,b in zip(pred,y):
    d=st.mean((i-j)**2 for i,j in zip(a,b));yield d/(1+d)
  values=[st.mean(err(p)) for p in preds]
  assert max(abs(x-y) for x,y in zip(l,values))<1e-12
  yield u,values
def judge(ws,U,L):
 first=[sum(u[i]*ws[i][k] for i in range(24)) for k in range(3) for u in U]
 indices=[min(range(3),key=lambda j:first[16*j+t]) for t in range(16)]
 out=[l[k] for k,l in zip(indices,L)]
 return sum(out)/16,sum(out[8:])/8,sum((first[16*k+t]-L[t][k])**2 for k in range(3) for t in range(16))/48
def verify():
 spec=load('PROTOCOL_XIV.json');results=load('RESULTS_XIV.json');maxgap=0.;raw=[]
 for n,group in zip(spec['parents'],results['groups']):
  a=gz(f'traces13/rest-{n}.gz')['logs'];p=gz(f'traces13/probe-{n}.gz');units=[]
  for i in range(3):
   init=p[i]['own']['router']['W'] if p[i] else a[i]['A']['W']
   U,L=zip(*losses(gz(f'evaluation14/{n}-{i}.gz')['test']))
   record=gz(f'runs14/{n}-{i}.gz');row={}
   for k,z in record.items():
    assert len(z['events'])==len(z['W'])==60
    loss,mir,_=judge(z['W'][-1],U,L)
    row[k]=loss;row[k+'M']=mir
    if k=='noWrite':assert z['W'][-1]==init
    if k=='full':
     mse=judge(init,U,L)[-1];brier=[]
     for ev,w in zip(z['events'],z['W']):
      if ev[0] in ('REEVALUATE','PROBE','PRACTICE'):
       new=judge(w,U,L)[-1]
       outcome=.5 if abs(mse-new)<=1e-12 else int(new<mse)
       prob=min(1,max(0,ev[7][1]+.5))
       brier.append((prob-outcome)**2);mse=new
     row['prob']=st.mean(brier) if brier else .25
   units.append(row)
  avg={k:st.mean(x[k] for x in units) for k in units[0]}
  for k in spec['arms']:
   maxgap=max(maxgap,abs(avg[k]-group[k]['60']['loss']),abs(avg[k+'M']-group[k]['60']['transfer']))
  v=avg['full'];raw.append([avg['noSource']-v,.25-avg['prob'],avg['noWrite']-v,avg['noLink']-v,avg['noEval']-v,avg['originalM']-avg['fullM']])
  maxgap=max(maxgap,max(abs(x-y) for x,y in zip(raw[-1],results['delta'][len(raw)-1])))
 for a,b in zip(zip(*raw),results['primary']):
  w=sum(x>1e-12 for x in a);l=sum(x< -1e-12 for x in a)
  assert min(1.,12*sum(math.comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))==b['p']
  assert abs(st.stdev(a)-b['sd'])<1e-11
 assert maxgap<1e-11
 print('max difference',maxgap)
 with open('INDEPENDENT_XIV.json','x') as f:json.dump(dict(maxgap=maxgap,differences=raw),f)
if __name__=='__main__':verify()
