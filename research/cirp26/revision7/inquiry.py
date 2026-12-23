from base7 import *
from revision7.uncertainty import Calibrator,design
def inadequacy(n,m):
 # Pre-existing predictors evaluated on the same motor and scene; control classes withheld.
 stream={}
 for k in range(4):
  gen=np.random.default_rng([n,736,k]);q=Calibrator();records=[]
  for i in range(48):
   b=Bench(pairid(n),0,900000+n*57+i);pair=b.sample()
   a=int(gen.integers(1,5));x=sense(pair[None])[0];u=options(x,0)
   pred=np.stack([m.predict(u)[a],m.predict(u,drop=max(0,len(m.nodes)-1))[a]])
   axis=np.argmax(abs(pred.mean(0)));motion=pred[:,axis]-x[8+axis]
   probs=1/(1+np.exp(-np.clip(motion/1.6,-6,6)))
   r=q.predict(probs)
   # Sensorimotor response observed only after forecast.
   e=b.truth['effects'][a]
   if k==1:e=-e
   if k==2 and i<24:e=np.zeros(2)
   if k==3:e=gen.choice([-5,5],2)
   pos=b.truth['p'];v=b.truth['v']
   frame=draw(pos+v+e,*b.args)
   displacement=sight(frame)[:2]-x[:2]-x[8:10]
   y=int(displacement[axis]>1.e-7)
   q.learn(r,y)
   records.append(dict(**r,y=y,x=x,a=a,axis=axis,displacement=displacement,odds=q.odds.copy()))
  stream[str(k)]=records
 return stream
def calcs(rows,field):
 p=np.array([a[field] for a in rows]);y=np.array([a['y'] for a in rows])
 return dict(brier=loss(p,y),nll=-np.log(np.where(y,p,1-p)).mean(),ece=sum(abs(((p-y)*(np.floor(10*p)==i)).mean()) for i in range(10)),high=np.mean(abs(p-y)>=.9),confidence=np.maximum(p,1-p).mean(),accuracy=np.mean((p>.5)==y))
def metric16(d):
 out={}
 for k,v in d.items():
  u=np.array([r['missing'] for r in v]);agreement=[r for r in v if abs(r['models'][0]-r['models'][1])<.04]
  out[k]=dict(full=calcs(v,'p'),old=calcs(v,'prior'),first=calcs(v[:24],'p'),late=calcs(v[24:],'p'),unknown=u[24:].mean(),flag=np.mean(u[24:]>.5),delay=next((i+1 for i,t in enumerate(u) if t>.5),49),consensus=len(agreement),jointWrong=sum(all((np.array(a['models'])>.5)!=a['y']) for a in agreement))
 s=np.array([[a['missing'] for a in d[k][24:]] for k in ('1','0')]);v=s[0,:,None]-s[1]
 out['auc']=np.mean(v>0)+.5*np.mean(v==0)
 return out
styles=['full','random','count','fixed','planner','passive','frozen','noHistory','noCore']
def simulate(n):
 # Each archive block is an unlabeled history of interactions with one device.
 g=np.random.default_rng([n,733]);scenes=[];archive=[]
 for env in range(3):
  table=np.tile(g.integers(0,2,16),(4,1))
  ids=g.choice(16,5,replace=False)
  table[:,ids]=g.integers(0,2,(4,5))
  while len(np.unique(table,axis=0))<4:table[:,ids]=g.integers(0,2,(4,5))
  # Earlier physical outcomes, 8 repetitions per sequence in balanced order.
  seen=(g.random((4,8,16))<(.04+.92*table[:,None])).astype(int)
  archive.append(seen)
  for j in range(8):
   target=int(g.integers(4))
   draws=g.random((5,16))
   feedback=(draws<(.04+.92*table[target])).astype(int)
   scenes.append((env,seen,feedback,target,table))
 return scenes
def run17(n):
 hist={a:np.zeros(16) for a in styles};records=[]
 for j,(env,seen,feedback,target,oracle) in enumerate(simulate(n)):
  estimates=(seen.sum(1)+.5)/9
  v=estimates.var(0)*0+np.mean(estimates*(1-estimates),0)
  paths={}
  for a in styles:
   gen=np.random.default_rng([n,j,731]);counts=np.zeros(16);w=np.ones(4)/4;log=[]
   prior=hist[a].copy() if a!='noHistory' else np.zeros(16)
   for t in range(5):
    ties=gen.random(16);scores=design(estimates,w,v,prior,counts,a,ties)
    idx=int(np.lexsort((ties,scores))[-1]) if a!='passive' else paths['full'][t]['ix']
    cuts={}
    if a=='full':
     for key in ('hypotheses','history','variance','visits'):
      changed=[np.roll(z,1) if key==tag else z for tag,z in zip(('hypotheses','variance','history','visits'),(w,v,prior,counts))]
      val=design(estimates,*changed,a,ties)
      cuts[key]=[int(np.lexsort((ties,val))[-1]),val]
    y=int(feedback[t,idx]);like=estimates[:,idx] if y else 1-estimates[:,idx]
    after=w*like;after/=after.sum()
    if a=='frozen':after=w.copy()
    log.append(dict(before=w,ix=idx,sequence=[idx//4+1,idx%4+1],score=scores,tie=ties,cuts=cuts,after=after,y=y))
    if a not in ('frozen','noHistory'):hist[a][idx]=.8*hist[a][idx]+.2*np.sum(after*np.log(after/w))
    w=after;counts[idx]+=1
   paths[a]=log
  records.append(dict(env=env,j=j,history=seen,actual=feedback,oracle=oracle,target=target,paths=paths))
 return records
def metric17(d):
 result={}
 for a in styles:
  v=[]
  for r in d:
   k=r['target'];h=r['paths'][a];w=np.array(h[-1]['after'])
   v.append([np.log2(4*w[k])/10,float(w[k]==w.max())/sum(w==w.max()),next((2*(i+1) for i,t in enumerate(h) if t['after'][k]>=.8),12),loss(w@np.array(r['oracle']),np.array(r['oracle'])[k])])
  z=np.array(v);result[a]=dict(bits=z[:,0].mean(),accuracy=z[:,1].mean(),cost=z[:,2].mean(),transfer=z[8:,0].mean(),prediction=z[:,3].mean())
 result['cuts']={k:np.mean([v['ix']!=v['cuts'][k][0] for r in d for v in r['paths']['full']]) for k in d[0]['paths']['full'][0]['cuts']}
 return result
