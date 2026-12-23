"""Exploratory, paired replay of the same training observations on novel held-out forks."""
from analysis4 import *
from methods4 import outputs
from retention4 import rebuild
from itertools import product
def span(d):
 # Close binary arithmetic subexpressions under one more binary combination.
 # Equivalent linear expressions share a coefficient vector and a single slot.
 terms={tuple(v):j for j,v in enumerate(np.eye(d,dtype=int))}
 for _ in range(2):
  before=list(terms.items())
  for (x,a),(y,b) in product(before,before):
   for sign in (1,-1):
    coef=tuple(i+sign*j for i,j in zip(x,y))
    tree=(int(sign<0),a,b)
    if coef not in terms or length(terms[coef])>length(tree):terms[coef]=tree
 return np.array(list(terms)),list(terms.values())
def invent(coef,terms,x,y,gen):
 # Discovery: choose short descriptions that cover different residuals.
 train=32
 mat=(coef@x.reshape(len(x),-1,2).transpose(1,0,2).reshape(x.shape[1],-1)).reshape(len(coef),len(x),2)
 costs=np.log1p(np.sum((mat-y)**2,axis=-1)/2)+np.log(train)*np.array([length(t) for t in terms])[:,None]/train
 ranked=[];best=np.full(train,100.)
 for j in range(32):
  utility=np.minimum(costs[:,:train],best).mean(1)+.015*costs[:,:train].mean(1)
  utility[ranked]=np.inf;i=int(utility.argmin());ranked.append(i)
  best=np.minimum(best,costs[i,:train])
 def prune(indices):
  # Selection: independent last 16 observations. Mixture adequacy and complexity.
  indices=list(map(int,indices));lik=np.exp(-2*costs[indices,train:]);val=1.e30
  prefix=0;kept=[]
  while len(kept)<6:
   score=-np.log(np.maximum(1.e-100,(lik+prefix)/(1+len(kept)))).sum(1)+(1+len(kept))*np.log(len(y)-train)
   score[kept]=np.inf;i=int(np.argmin(score))
   if score[i]>=val:break
   kept.append(i);prefix=prefix+lik[i];val=score[i]
  return [terms[indices[k]] for k in kept]
 random=gen.choice(len(coef),len(ranked),replace=False)
 return prune(ranked),prune(random),dict(selected=ranked,random=random.tolist(),discovery=costs[:,:train].mean(1).round(6).tolist())
def evalbank(bank,x,changes):
 actual={0:changes[0]};remaining=list(range(1,11));st=[]
 for j in range(3):
  d=plan(bank,x,actual,'A',None,remaining)
  st.append([d['posterior'],d['raw'],d['separation'],d['support'],d['proposal']])
  if j<2:
   idx=d['proposal'];actual[idx]=changes[idx];remaining.remove(idx)
 return st
def run(n,base,coef,terms,d):
 p,s0=parent4(n,base);f=d/f'{n}-{time.time_ns()}.zip'
 tests=variants(n,[[1,'ABC',2],[2,'ABC',2],[3,'ABC',2]],97401)
 with source4(n) as z,zipfile.ZipFile(f,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as out:
  end,se=rebuild(z,'arms/A/cycle24',base,s0)
  begin=loadz(z,'arms/A/final');old=forest(begin['bank'])
  data=loadz(z,'arms/A/train');train=stream(z,'learn')
  raw(out,'held',tests)
  records={};models={};allinputs={}
  for source,s in [('online',se),('anchored',s0)]:
   inputs=[];y=[]
   for rec,(pr,_) in zip(data,train):
    x=np.array(rec['inputs'])
    if source=='anchored':x[:,0]=senses(pr,s0,p.b)[0][:,0]
    for step in rec['steps']:inputs.append(x[step[0]]);y.append(step[3])
   fitted,control,trace=invent(coef,terms,np.stack(inputs),np.array(y),np.random.default_rng([n,114]))
   store(out,source+'/discovery',trace)
   fresh=[senses(row[0],s,end)[0] for row in tests]
   array(out,source+'/inputs',features=fresh,train=inputs,outcomes=y)
   for name,bank in [('old',old),('compose',fitted),('random',control)]:
    key=source+'_'+name;models[key]=bank
    records[key]=[evalbank(bank,x,np.stack([sight(v)[:2]-sight(w[1])[:2] for v,w in zip(row[1],row[0][0])])) for row,x in zip(tests,fresh)]
  store(out,'models',models);store(out,'records',records)
 report={}
 for name,log in records.items():
  a={}
  for typ in ('A','B','AB','C'):
   sub=[(q[-1][0],row[3]['role']) for q,row in zip(log,tests) if row[3]['kind'] in typ]
   a[typ]=endpoint([y for v,y in sub],[v for v,y in sub])
  report[name]=a
 assert not blocked
 write4(d/f'{n}.json',dict(file=f.name,sha=sha4(f),scores=report,bank=models))
def main():
 d=DEST/'transfer4';d.mkdir(exist_ok=True);verify4()
 mutex=(ROOT/'transfer4.lock').open('a+b');msvcrt.locking(mutex.fileno(),msvcrt.LK_NBLCK,1)
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 if not (d/'scope.json').exists():write4(d/'scope.json',dict(time=time.time(),script=sha4(Path(__file__)),scope='Post hoc diagnostic ONLY. Same 48 recorded transitions, first 32 search, last 16 validation. Independent new draws from prior three test families. Factorial original vs breadth closure (+,-) vs random proposal shortlist with identical validation; final vs pre-practice motor calibration. No engine labels in induction. Report AB Brier and C deviation.'))
 assert read4(d/'scope.json')['script']==sha4(Path(__file__))
 coef,terms=span(10);state=parents();rows=[]
 if not (d/'grammar.json').exists():write4(d/'grammar.json',terms)
 for n in read4(ROOT/'protocol4.json')['seeds']:
  gate4(d);done=d/f'{n}.json'
  if not done.exists():run(n,state,coef,terms,d)
  item=read4(done);assert sha4(d/item['file'])==item['sha'];rows.append(item)
 report={}
 for key in rows[0]['scores']:
  report[key]={kind:mean(x['scores'][key][kind]['Brier'] for x in rows) for kind in ('A','B','AB','C')}
  report[key]['C_dev']=mean(x['scores'][key]['C']['deviation'] for x in rows)
  report[key]['wrong90']=sum(x['scores'][key]['C']['wrong90'] for x in rows)
  report[key]['wins_old']=sum(x['scores'][key]['AB']['Brier']<x['scores']['online_old']['AB']['Brier'] for x in rows)
 print(len(terms),report);write4(d/'summary.json',report)
if __name__=='__main__':main()

