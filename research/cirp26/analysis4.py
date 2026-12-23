from channels4 import *
from methods4 import length,key
from math import comb
from collections import Counter
def tree(x):
 if isinstance(x,int):return x
 return (x[0],tree(x[1]),tree(x[2]))
def forest(seq):return list(map(tree,seq))
def sign(a,b):
 ds=[x-y for x,y in zip(a,b)];w=sum(v<0 for v in ds);n=sum(v!=0 for v in ds)
 p=min(1.,2*sum(comb(n,i) for i in range(max(n-w,w),n+1))/2**n)
 return dict(n=n,wins=w,mean_difference=mean(ds),p=p,pass_test=bool(mean(ds)<0 and w>n/2 and p<=.025))
def endpoint(ys,ps):
 y=np.array(ys);p=np.array(ps);conf=np.maximum(p,1-p)
 right=((p-.5)*(y-.5)>0).astype(float);right[abs(p-.5)<1e-10]=.5
 bins=np.minimum(4,((conf-.5)*10).astype(int))
 ece=sum((bins==i).mean()*abs(conf[bins==i].mean()-right[bins==i].mean()) for i in set(bins))
 return dict(n=len(p),Brier=float(np.mean((p-y)**2)),accuracy=float(right.mean()),confidence=float(conf.mean()),ece=float(ece),
             deviation=float(abs(p-.5).mean()),wrong90=int(np.sum((right==0)&(conf>=.9))))
def assess(log,truth):
 levels={}
 for name in ('all','AB','A','B','C','L1','L2','L3'):
  ids=[i for i,r in enumerate(truth) if name=='all' or r['kind'] in name or (name=='L'+str(r['layout']) and r['kind']!='C')]
  levels[name]=[endpoint([truth[i]['role'] for i in ids],[log[i]['evidence'][t]['p'] for i in ids]) for t in range(3)]
 return levels
def direct(bank,entry,arm='A',policy='free'):
 f=np.array(entry['inputs']);y0=np.array(entry['y0'])
 d=plan(bank,f,{0:y0},arm,None,list(range(1,11)))
 return d
def counter(bank,entry,post,mode='A',force=None):
 x=np.array(entry['inputs']);actual={0:np.array(entry['y0'])}
 remaining=list(range(1,11));indices=[]
 for j in range(3):
  model=plan(bank,x,actual,mode,None,remaining)
  if j<2:
   i=int(model['proposal']) if force is None else force[j]
   remaining.remove(i);actual[i]=post[i];indices.append(i)
 return model['posterior'],indices
def ablations(trees,test,truth,after):
 # Replay the specific held context with identically available alternatives.
 responses=[]
 for i,q in enumerate(test):
  responses.append(np.array([sight(y)[:2] for y in after[i]])-np.array(q['inputs'])[:,2]-[48.,30.])
 # Use exact optical centroids, including the reference point.
 def trial(bank):
  pairs=[counter(bank,v,r) for v,r in zip(test,responses)]
  loss=mean((x[0]-t['role'])**2 for x,t in zip(pairs,truth) if t['kind']!='C')
  return dict(Brier=loss,choice=[x[1] for x in pairs],posterior=[x[0] for x in pairs])
 actual=trial(trees);base=trial([q for q in trees if isinstance(q,int)] or list(range(10)))
 effects=[]
 for j,q in enumerate(trees):
  if length(q)<2:continue
  comparison=trial(trees[:j]+trees[j+1:] or list(range(10)))
  effects.append(dict(tree=q,removed=comparison['Brier'],delta=comparison['Brier']-actual['Brier'],prediction_change=float(np.mean(abs(np.array(actual['posterior'])-comparison['posterior'])))))
 return dict(full=actual,without=base,individual=effects)
def inspect4(seed,z):
 test=loadz(z,'novel/oracle');train=loadz(z,'learn/oracle');info={};campaign=[];trace=[]
 with np.load(BytesIO(z.read('novel/raw.npz'))) as file:after=file['outcomes']
 for arm in 'ABCDEFGHI':
  path='arms/'+arm
  v=loadz(z,path+'/test');learning=loadz(z,path+'/train')
  result=loadz(z,path+'/final');bank=forest(result['bank']);revs=loadz(z,path+'/discovery')
  assert not any(r['llm'] for r in v+learning)
  if arm=='H':assert all(rec['params'][0]==rec['params'][1] for rec in learning)
  assert all(len(r['steps'])==2 for r in learning+v)
  novel=set(q for q in bank if length(q)>=2)
  introduced={tree(t) for h in revs for t in h['pool'] if length(tree(t))>=2}
  retained={tree(t) for h in revs for t in h['retained'] if length(tree(t))>=2}
  eliminated=retained-novel
  hits=[];uncertain=[]
  for i,(r,t) in enumerate(zip(v,test)):
   ids=[m[0] for m in r['steps']]
   clear=[abs(np.array(t['latent'][u][:2])-t['latent'][u][2:4]).sum()>.1 for u in ids]
   if t['kind']=='B':hits.append(any(clear))
   if t['kind']=='C':uncertain.append(abs(r['evidence'][2]['p']-.5)-abs(r['evidence'][0]['p']-.5))
   if arm=='A':
    trace.append(dict(seed=seed,episode=i,kind=t['kind'],layout=t['layout'],probes=ids,changed=bool(any(clear)),
        posterior=[q['p'] for q in r['evidence']],raw=[q['raw'] for q in r['evidence']],failure=[q['failure'] for q in r['evidence']]))
  info[arm]=dict(scores=assess(v,test),introduced=len(introduced),retained_once=len(retained),replaced=len(eliminated),
    held=len(novel),probes=sum(hits),confidence_drift_C=mean(uncertain),time=result['training']+result['evaluation'])
  if arm=='A':
   campaign=ablations(bank,v,test,after)
   campaign['tree_set']=sorted(map(key,novel))
   campaign['single_effect']=sum(x['delta']>1.e-10 for x in campaign['individual'])
   campaign['whole_effect']=campaign['without']['Brier']>campaign['full']['Brier']+1.e-10
   campaign['diagnosis_gap']=abs(info[arm]['scores']['AB'][-1]['Brier']-campaign['full']['Brier'])
 return dict(info=info,ablations=campaign,trace=trace)
def main():
 validate=verify4;validate()
 folder=DEST/'evaluation4';folder.mkdir(exist_ok=True)
 f=(ROOT/'analysis4.lock').open('a+b');msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
 rows=[];deadline=time.time()+1600
 for n in read4(ROOT/'protocol4.json')['seeds']:
  while not (DEST/'formal4'/f'{n}.json').exists():
   gate4(folder)
   if time.time()>deadline:raise SystemExit('timed out')
   time.sleep(3)
  gate4(folder);out=folder/f'{n}.json'
  if not out.exists():
   with source4(n) as z:write4(out,inspect4(n,z))
  rows.append(read4(out))
 results={};overall={};losses={}
 for arm in 'ABCDEFGHI':
  vals=[r['info'][arm] for r in rows]
  loss=[r['scores']['AB'][-1]['Brier'] for r in vals];losses[arm]=loss
  levels={name:[{k:mean(r['scores'][name][i][k] for r in vals) for k in scores[0]} for i in range(3)] for name,scores in vals[0]['scores'].items()}
  results[arm]=dict(AB=mean(loss),scenes=levels,first=levels['AB'][0]['Brier'],acc=levels['AB'][2]['accuracy'],
    mean_time=mean(r['time'] for r in vals),informative=sum(r['probes'] for r in vals),c_drift=mean(r['confidence_drift_C'] for r in vals),
    direct={k:sum(r[k] for r in vals) for k in ['introduced','retained_once','replaced','held']})
 screen=[];allterms=set()
 for j,r in enumerate(rows):
  q=r['ablations'];allterms.update(q['tree_set'])
  cond=q['whole_effect'] and losses['A'][j]<min(losses['C'][j],losses['D'][j])
  screen.append(dict(seed=r['trace'][0]['seed'],eligible=bool(cond and q['tree_set']),terms=q['single_effect'] if cond else 0,without=q['without']['Brier'],gap=q['diagnosis_gap']))
 report=dict(groups=results,comparisons={a:sign(losses['A'],losses[a]) for a in 'CD'},eligible=sum(q['eligible'] for q in screen),
   effective=sum(q['terms'] for q in screen),unique=sorted(allterms),branches=screen,max_replay_error=max(q['gap'] for q in screen),losses=losses)
 print(report['comparisons'],report['eligible'],report['max_replay_error'])
 write4(DEST/'results4.json',report)
if __name__=='__main__':main()

