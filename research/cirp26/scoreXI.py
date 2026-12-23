from runXI import *
def reduce11(values,fn):
 if isinstance(values[0],dict):return {k:reduce11([v[k] for v in values],fn) for k in values[0]}
 return fn(values)
def measure(v):
 y=np.array(v['yAll']);a=v['a'];k=v['k']
 z=risk(v['p'],y);base=risk(v['base'],y);gap=sorted(v['f'])
 e=np.mean((v['p']-y)**2,axis=1)
 return dict(risk=z.mean(),mse=e.mean(),chosen=z[a],gain=(base-z).mean(),old=k==0,short=k==1,residual=k==2,
  switch=a!=v['native'],gap=gap[1]-gap[0],advantage=v['f'][0]-min(gap),overrodeCorrect=k!=0 and base[a]<=.5 and z[a]>.5,
  avoided=k!=0 and base[a]>.5 and z[a]<=.5,improved=z[a]<base[a]-1.e-12,worse=z[a]>base[a]+1.e-12,
  confidenceError=abs(v['f'][k]-z[a]),disagreement=np.mean((np.array(v['p'])-v['base'])**2),heldError=base[a]>.5 and k==0,
  abstainMotion=a==0,nonTieSwitch=a!=v['native'] and v['orig'].count(max(v['orig']))==1)
def metrics(d):
 scores={}
 for k in arms:
  rows=[v['arms'][k]['rows'] for v in d['branches']]
  scores[k]={}
  for tag in ('stable','changed','outlier','all'):
   sample=[measure(r) for seq in rows for r in seq if tag=='all' or r['tag']==tag]
   scores[k][tag]=reduce11(sample,np.mean)
  scores[k]['switchRate']=np.mean([b['k']!=a['k'] for seq in rows for a,b in zip(seq,seq[1:])])
  scores[k]['routingDiversity']=np.mean([len(set(r['k'] for r in seq)) for seq in rows])
 return scores
def effects(s):
 def diff(k,tag='all'):return s[k][tag]['risk']-s['full'][tag]['risk']
 return dict(correct=diff('native','changed'),retain=diff('native','stable'),agency=diff('passive'),context=diff('mean'),online=diff('frozen'))
def ablate(d):
 samples=[];events=[]
 for i,v in enumerate(d['branches']):
  rows=v['arms']['full']['rows']
  trace=v['training']
  rng=np.random.default_rng([d['seed'],i,611])
  modes=['full','pastOnly','afterOnly','shuffle','peer','external','noPrev','selfOnly']
  models={k:Router() for k in modes}
  def mask(k,u):
   u=np.array(u).copy()
   if k=='external':u[11:]=0
   if k=='noPrev':u[-3:]=0
   if k=='selfOnly':u[1:11]=0
   return u
  for k,r in models.items():
   if k=='afterOnly':continue
   t=d['branches'][(i+1)%3]['training'] if k=='peer' else trace
   ys=rng.permutation(len(t)) if k=='shuffle' else range(len(t))
   for (u,_),j in zip(t,ys):r.update(mask(k,u),np.array(t[j][1]))
  last=np.zeros(3);first={}
  for t,row in enumerate(rows):
   u=np.array(row['u']);y=np.array(row['loss']);a=row['a']
   res={}
   for k,r in models.items():
    x=mask(k,u)
    z,f=r.decision(x,'full')
    if k=='full':
     assert np.allclose(f,row['f'],atol=1e-11,rtol=0) and z==row['k']
    res[k]=dict(different=z!=row['k'],risk=y[z],relative=y[z]-y[row['k']],forecast=np.mean((y-f)**2),nonNative=z!=0)
    if k!='pastOnly':r.update(x,y)
   samples.append(res)
   for tag,flag in dict(retrieval=row['k']==1,residual=row['k']==2,retain=row['k']==0,action=row['a']!=row['native'],advantage=y[row['k']]+1e-12<y[0],adverse=y[row['k']]>y[0]+1e-12,history=res['afterOnly']['different']).items():
    if flag and tag not in first:first[tag]=t
   last=y
  events.append(dict(n=d['parent'],i=i,first=first,actions=[a['a'] for a in rows],route=[a['k'] for a in rows]))
 return reduce11(samples,np.mean),events
if __name__=='__main__':
 cfg=read('PROTOCOL_XI.json');rows=[];e=[];ab=[];events=[]
 for n in cfg['parents']:
  d=get11(n);m=metrics(d);rows.append(m);e.append(effects(m));a,v=ablate(d);ab.append(a);events.extend(v)
 res=reduce11(e,lambda a:stats(a,5))
 put('RESULTS_XI.json',dict(protocol=sha(root/'PROTOCOL_XI.json'),summary=res,paired=e,arms=reduce11(rows,stats),rows=rows))
 put('HISTORY_XI.json',dict(summary=reduce11(ab,stats),rows=ab,design='Same logged chosen outcome, counterfactual forecasting only. No alternative action feedback.'))
 put('EVENTS_XI.json',events);print(res)

