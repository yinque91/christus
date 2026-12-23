"""Exploratory held-stream follow-up. Equal action head per candidate, no score, action ID, category, or signs supplied."""
from specificX import fit as fit_residual
from causalX import *
from scoreX import group
F=X/'follow';F.mkdir(exist_ok=True)
class Readout:
 def __init__(self):self.m=np.eye(47)*2;self.w=np.zeros(47)
 def pred(self,counts):
  c=counts.T.astype(float);c=(c-c.mean(0))/np.sqrt(1+c.var(0))
  return c,c@self.w
 def update(self,c,a):
  for r,y in zip(c,np.eye(5)[a]):
   v=self.m@r;k=v/(1+r@v);self.w+=k*(y-r@self.w);self.m-=np.outer(k,v)
def train(n,i,d,parent):
 b=starting(n,i,parent).bank
 u=Readout()
 for r in d['log'][i]:
  x=np.array(r['x']);v=x[8:10];a=r['a']
  h=b.infer(x,v)
  u.update(u.pred(h['counts'])[0],a)
  b.encode(x,v,a,np.array(r['y']),'past')
 return u
def extra(n,s,parent):
 d=readX(X,n);allrows=[];trained=[]
 for i in range(3):
  p=reload9((X/f'{n}-{i}.zip').read_bytes(),parent)
  h=train(n,i,d,parent);trained.append(h.w.copy())
  w=fit_residual(d['log'][i]);mean=np.mean([r['est'][0][0] for r in d['log'][i]])
  branches={}
  for k in ['native','scalar','mean','donor']:
   q=copy.deepcopy(p);rows=[]
   model=recover(d['snap'][-1][i][0],0);donor=recover(d['snap'][-1][(i+1)%3][0],0)
   for j in range(12):
    lab,pair=world(s,400+j,j%4)
    o,args=signals(q,pair);pred=args[2]
    obs=model.predict(*args)
    u=dict(scalar=obs[0][0],donor=donor.predict(*args)[0][0],mean=mean,native=0)[k]
    c=float(np.clip(w@[1,u],0,1)) if k!='native' else 0.
    actPred=h.pred(o[4]['counts'])[1]
    score=o[4]['score']+c*(1-c)*np.sum(obs[1]**2,axis=1)
    a=int(np.lexsort((o[6],score))[-1])
    y=np.stack([sight(lab.apply(b))[:2]-args[0][:2] for b in range(5)])
    rows.append(dict(x=args[0],a=a,pred=pred+c*obs[1],y=y,score=score,c=c,u=u,actPred=actPred,old=obs[0][2:7],support=o[6],reg=args[1]))
    actual=advance(q,o,a,lab.apply(a),j)
    model.update(obs,a,actual,pred,[0,0])
   branches[k]=rows
  allrows.append(branches)
 result={}
 for k in allrows[0]:
  rows=sum([v[k] for v in allrows],[])
  result[k]=np.mean([(r['pred']-r['y'])**2 for r in rows])
 for k in ['actPred','old']:
  votes=[];hits=[]
  for block in zip(*(v['native'] for v in allrows)):
   act=[v['a'] for v in block]
   for v in block:
    z=v[k][act];votes.append(float(v[k][v['a']]==max(z))/sum(z==max(z)))
    hits.append(np.argmax(v[k])==v['a'])
  result[k]=np.mean(votes);result[k+'Hit']=np.mean(hits)
 result.update(selfVsMean=result['mean']-result['scalar'],selfVsDonor=result['donor']-result['scalar'],selfVsNative=result['native']-result['scalar'],vsOld=result['actPred']-result['old'])
 return dict(n=n,s=s,weights=trained,rows=allrows,metrics=result)
if __name__=='__main__':
 if 'freeze' in sys.argv:
  put('follow2_protocolX.json',dict(code=sha(root/'follow2X.py'),seeds=list(range(172000,172032)),kind='Post hoc exploratory. All 47 memory partition counts. Candidate symmetric RLS frozen before new streams. 12 new actual simulated steps each. Change only input accuracy forecast or replace by mean or fixed donor. No promotion.'))
 else:
  ft=read('follow2_protocolX.json');assert sha(root/'follow2X.py')==ft['code']
  p=origin();metrics=[]
  for n,s in zip(read('PROTOCOL_X.json')['parents'],ft['seeds']):
   control()
   if not (F/f'{n}.json').exists():writeX(F,n,extra(n,s,p),[])
   metrics.append(readX(F,n)['metrics'])
  z=group(metrics);put('FOLLOWUP_X.json',dict(summary=z,rows=metrics));print({k:v['mean'] for k,v in z.items()})


