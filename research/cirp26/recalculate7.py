"""Standard library only. Verify raw evidence and primary effects without learner code."""
import gzip,json,statistics as st,math,hashlib
from pathlib import Path
def read(s):return json.loads(Path(s).read_bytes())
def raw(tag,n):
 d=read(f'raw7/{tag}-{n}.idx');p=Path('raw7',d['file'])
 assert hashlib.sha256(p.read_bytes()).hexdigest()==d['sha'] and d['llm']==0
 with gzip.open(p) as z:return json.load(z)
def flat(x):
 if isinstance(x,list):
  for r in x:yield from flat(r)
 else:yield x
def err(p,y):
 return st.mean((a-b)**2 for a,b in zip(flat(p),flat(y),strict=True))
def value(e):return err(e['p'],e['y'])
def main():
 d=read('RESULTS_VII.json');params=read('PROTOCOL_VII.json');diff=[];n17=0;n16=0;nodes=0
 for i,n in enumerate(d['seeds']):
  core=raw('core',params['previous']['seeds'][i])
  def e14(a):return st.mean(err(u['pred'],u['truth']) for u in core[a]['rows'][30:])
  v=raw('study',n)
  def e15(a):return st.mean(value(v['E15'][k]['arms'][a]['novel']) for k in 'BCDEFGH')
  p16=[]
  for k,h in v['E16'].items():
   num=[.5,.5];odds=[1.,1.,.5]
   for u in h:
    probs=u['models']+[num[1]/sum(num)];q=sum(p*b for p,b in zip(probs,odds))/sum(odds)
    diff.append(abs(q-u['p']));n16+=1
    y=u['y'];odds=[b**.92*(p if y else 1-p) for p,b in zip(probs,odds)]
    num=[t*.94+int(j==y) for j,t in enumerate(num)]
    if k=='1':p16.append((st.mean(u['models'])-y)**2-(q-y)**2)
  gain=[]
  for h in v['E17']:
   target=h['target'];g={}
   for a,path in h['paths'].items():
    w=[.25]*4
    for t,r in enumerate(path):
     j=r['ix'];assert r['y']==h['actual'][t][j]
     probs=[(.5+sum(z[j] for z in hist))/9 for hist in h['history']]
     if a!='frozen':
      w=[p*b if r['y'] else (1-p)*b for p,b in zip(probs,w)]
      w=[b/sum(w) for b in w]
     diff.extend(abs(p-u) for p,u in zip(w,r['after']));n17+=1
    g[a]=math.log2(4*w[target])/10
   gain.append(g['full']-g['count'])
  u=v['E18'];nodes+=len(u['nodes'])
  with gzip.open(f'raw6/main-{132000+n%32}.gz') as f:m=json.load(f)['training']['graph']
  from solver7 import fitted
  ps=fitted(m,u['network'],u['x'][90:180])
  network=err(ps,u['y'][90:180])
  diff.append(abs(network-u['cases']['C']['network']))
  diff.append(abs(err(u['p'][90:180],u['y'][90:180])-u['cases']['C']['full']))
  def end(a):return value(v['E19'][a]['phases'][-1]['probes']['C'])
  result=dict(E14=e14('C')-e14('A'),E15=e15('frozen')-e15('full'),E16=st.mean(p16),E17=st.mean(gain),E18=network-err(u['p'][90:180],u['y'][90:180]),E19=end('linear')-end('full'))
  diff.extend(abs(q-d['rows'][i][k]) for k,q in result.items())
 for k,q in d['primary'].items():
  v=[r[k] for r in d['rows']];m=sum(x!=0 for x in v);w=sum(x>0 for x in v)
  p=sum(math.comb(m,i) for i in range(m+1) if abs(2*i-m)>=abs(2*w-m))/2**m
  diff.extend([abs(p-q['p']),abs(st.mean(v)-q['mean'])])
 assert max(diff)<1e-8 and nodes==40
 print('PASS 32 paired seed summaries, 6 endpoints, E16 forecasts',n16,'E17 updates',n17,'archived units',nodes,'maximum difference',max(diff))
if __name__=='__main__':main()
