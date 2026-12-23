"""Data-only audit. Only the archived numerical predictor is imported from CHRISTUS."""
from pathlib import Path
import json,sys,os,gzip,io,zipfile,hashlib,collections
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
sys.path.append(str(Path.home()/'workspace/WPHR/.venv/Lib/site-packages'))
import numpy as np
from selfX import Model,feed
def read(f):return json.loads(Path(f).read_bytes())
def gz(f):return json.load(gzip.open(f))
def components(file):
 with zipfile.ZipFile(file) as z:
  bank=json.loads(z.read('bank'))
  with np.load(io.BytesIO(z.read('p.npz')),allow_pickle=False) as b:
   def hashparts(*ks):
    h=hashlib.sha256()
    for k in ks:h.update(b[k].tobytes())
    return h.hexdigest()
   return dict(path=file,t=json.loads(str(b['core__meta'].item()))['step_index'],bank=len(bank['ids']),mask=hashparts('core_mask','core_P_mask','core_Q_mask','core_U_mask'),weights=hashparts(*['core_'+k for k in ('W','P','Q','U','b','bc','tau')]),state=hashparts('core_h','core_c'),net=hashparts('net.enc','net.edge','net.slow'),reg=hashparts('reg.transition'),world=hashparts('world.weights'),coord=hashparts('coord.link'),eyes=hashparts('eye.protos','eye.pairs'))
def fit(history):
 m=Model()
 for r in history:feed(m,r)
 return m
def predict(m,r):return m.predict(*[np.array(r[k]) for k in ('x','reg','pred')])
def audit(n):
 ix=gz(f'ix/{n}.gz')['data'];x=gz(f'phaseX/{n}.gz');y=gz(f'phaseXI/{n}.gz');w=gz(f'phaseXII/wake-{n}.gz')
 h=gz(f'traces13/rest-{n}.gz')['logs'];probe=gz(f'traces13/probe-{n}.gz')
 models=[fit(v['log']) for v in ix]
 for i,v in enumerate(ix):
  a=f'{n}-{i}';paths=[f'ix/{a}-36.zip',f'ix/{a}-108.zip',f'phaseX/{a}.zip',f'phaseXI/{a}.zip',f'phaseXII/end-{a}.zip',f'traces13/rest-{a}.zip']
  if probe[i]:paths.append(f'traces13/practice-{a}.zip')
  components0=[components(p) for p in paths]
  assert [d['t'] for d in components0]==[4745,4817,5001,5037,5061,5253,5254][:len(paths)]
  history=v['log'];log=x['log'][i];assert len(history)==108 and len(log)==184
  g=np.random.default_rng([n,i,15]);perm=g.permutation(len(history))
  shuffled=fit([dict(r,y=history[j]['y']) for r,j in zip(history,perm)])
  variants=[models[i],models[(i+1)%3],shuffled,Model()]
  err=[];live=fit(history);gap=0;diff=0
  for j,r in enumerate(log):
   est=predict(live,r);gap=max(gap,np.max(np.abs(est[0]-r['est'][0])),np.max(np.abs(est[1]-r['res'])))
   scores=[];ac=r['a'];res=np.array(r['y'])-r['pred'][ac];ok=int(np.mean(res**2)<=1)
   for m in variants:
    z=predict(m,r);scores.append([(z[0][0]-ok)**2,np.mean((res-z[1][ac])**2)])
   err.append(scores);feed(live,r)
   if j in (0,45,91,183):
    stored=x['snap'][(0,45,91,183).index(j)][i][0]
    for k in ('w','r','inv','rv','last','risk'):diff=max(diff,np.max(np.abs(getattr(live,k)-stored[k])))
  assert max(diff,gap)<1e-9,(a,diff,gap)
  trials=gz(f'runs14/{a}.gz');z=trials['full'];allops=collections.Counter(e[0] for m in trials.values() for e in m['events'])
  full=collections.Counter(e[0] for e in z['events']);assert len(trials)==26 and sum(allops.values())==1560
  assert len(y['branches'][i]['arms']['full']['rows'])==36 and len(w['trials'][i]['live']['active']['rows'])==24
  labels=set('REST PAUSE CONTINUE RECALL REEVALUATE QUERY PROBE PRACTICE SHELVE RELEASE'.split())
  out=set(allops)-labels
  assert len(h[i])==22 and len(h[i]['A']['events'])==192
  yield dict(n=n,i=i,snapshots=components0,fitMax=gap,saveMax=diff,models=np.mean(err,axis=0),historyW=hashlib.sha256(models[i].w.tobytes()).hexdigest(),ops=full,allops=allops,outside=sorted(out),slotEnd=z['end']['step'],endN=z['end']['evaluator']['n'],startN=len(z['end']['counts'])-1,experienceUpdates=sum(len(e[6]) for e in z['events']),sameOriginal=trials['lifecycle']['events']==trials['original']['events'],replayWithoutPractice=int(not (full['PROBE']+full['PRACTICE'])),idScope=len(z['end']['counts']))
def aggregate(rows):
 assert len(rows)==96
 Q={}
 for k in ['mask','weights','state','net','reg','world','coord','eyes']:
  a=[[z[k] for z in x['snapshots']] for x in rows]
  Q[k]=dict(unique=len(set(sum(a,[]))),withinChanged=sum(len(set(b))>1 for b in a),groupsAt36=sum(len({z[0] for z in a[j:j+3]})>1 for j in range(0,96,3)),byTime=[len({z[t] for z in a if len(z)>t}) for t in range(7)])
 X=np.array([v['models'] for v in rows]).reshape(32,3,4,2).mean(1)
 stats=[]
 for j in (1,2,3):
  Y=X[:,j]-X[:,0];mu=Y.mean(0);half=Y.std(0,ddof=1)*2.04/np.sqrt(32)
  stats.append(dict(delta=mu,ci=[mu-half,mu+half],positive=(Y>1e-12).sum(0),negative=(Y< -1e-12).sum(0)))
 return dict(parts=Q,risk=X.mean(0),comparisons=stats,maxima=[max(v[k] for v in rows) for k in ('fitMax','saveMax')],full=sum((v['ops'] for v in rows),collections.Counter()),outside=[v['n'] for v in rows if v['outside']],snapshots=sum(len(v['snapshots']) for v in rows),inactive=sum(v['endN']==v['startN'] for v in rows),same=sum(v['sameOriginal'] for v in rows))
if __name__=='__main__':
 assert __debug__
 rows=[]
 for n in range(161000,161032):
  rows.extend(audit(n));print(n,flush=True)
 with open('audit15/branches.json','x') as f:json.dump(dict(rows=rows,summary=aggregate(rows)),f,default=lambda x:x.tolist(),allow_nan=False)
