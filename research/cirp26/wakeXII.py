from restXII import *
liveArms=['active','wait','random','conservative']
def evaluate12(n,s,p):
 d=get11(n);quietData=load12('quiet',n)
 # Evaluation stream created only in this separate post-silence process.
 cases=[]
 for j in range(24):
  w,pair=world(s,j+700,j%4)
  if 8<=j<16:w.outcome[1:]=w.outcome[[2,3,4,1]]
  frames=[w.apply(a) for a in range(5)]
  cases.append((pair,frames,'change' if 8<=j<16 else 'old'))
 trials=[];files=[]
 for i,b in enumerate(quietData['rows']):
  subj,m,r=restored(n,i,p,d)
  probes=[]
  for pair,frames,tag in cases:
   o=subj.observe(pair,True)
   z=m.predict(o[1],o[0].reg.project(),o[4]['pred'])
   u=r.input(o[1],o[0].reg.project(),z[0])
   preds=np.stack([o[4]['pred'],alternative(subj.bank,o[1],o[2]),o[4]['pred']+z[1]])
   scores=o[4]['score']+.25*((preds-preds[0])**2).sum(-1)
   acts=[int(np.lexsort((o[6],q))[-1]) for q in scores]
   pred={}
   for k,run in b['runs'].items():
    f=u@np.array(run['W'][-1]);idx=int(f.argmin());pred[k]=dict(method=idx,action=acts[idx],est=f)
   assert pred['wait']['method']==r.decision(u,'full')[0]
   y=np.array([sight(frame)[:2]-o[1][:2] for frame in frames])
   probes.append(dict(u=u,y=y,forecasts=preds,score=scores,support=o[6],opts=pred,tag=tag))
  live={}
  for k in liveArms:
   a=copy.deepcopy(subj);q=copy.deepcopy(r);q.W=np.array(b['runs'][k]['W'][-1])
   live[k]=play(a,copy.deepcopy(m),q,cases,'full',r)
   assert a.c.step_index==5061
   if k=='active':
    file=DX/f'end-{n}-{i}.zip'
    with file.open('xb') as f:f.write(checkpoint(a))
    files.append(file)
  trials.append(dict(live=live,probes=probes))
 return dict(trials=trials,n=n,s=s,llm=len(blocked)),files
if __name__=='__main__':
 lock,c,p=begin12()
 assert all((DX/f'quiet-{n}.json').exists() for n in c['parents'])
 for n,s in zip(c['parents'],c['seeds']):
  guard12()
  if (DX/f'wake-{n}.json').exists():load12('wake',n);continue
  v,f=evaluate12(n,s,p);save12('wake',n,v,f);print(n,flush=True)

