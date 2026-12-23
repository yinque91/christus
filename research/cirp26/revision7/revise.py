from base7 import *
from revision7.learner import Rival,scorepack,mixeval
from revision7.scenes import render
arms15=['full','frozen','random','passive','reset','fixed','remove','linear']
arms19=['full','fixed','freezeGraph','short','replay','forget','linear']
def menus(x,last):
 h=np.zeros((len(x),5,20));h[:,:,:10]=x[:,None];h[:,:,10:15]=np.eye(5)
 h[:,:,15:]=np.eye(5)[last][:,None,:];return h
def arrays(n,case,k,m):
 x,c,y,oracle=render(n,case,48,k)
 return x,c,y,oracle
def probe(n,case,m,split):
 x,c,y,oracle=render(n,case,18,split);last=np.arange(len(x))%5
 h=menus(x,last);o=menus(c,last)
 return h,o,scorepack(m,h),scorepack(m,o),y
def evaluate(model,e):
 x,h,p,r,y=e;pred=mixeval(model,p,x);other=mixeval(model,r,h)
 return dict(y=y,p=pred,alt=other,mse=loss(pred,y),depend=loss(pred,other))
def train(n,mode,model,m,stream,ref,slot):
 x,c,y,oracle=stream;g=np.random.default_rng([n,778,slot])
 last=int(getattr(model,'last',0));tr=[];memory=list(model.memory)
 for j in range(len(x)):
  if mode=='reset' and j and j%12==0:model=Rival(m)
  h=np.empty((5,20));h[:,:10]=x[j];h[:,10:15]=np.eye(5);h[:,15:]=np.eye(5)[last]
  prior=m.predict(h);d=model.candidates(prior,h)
  draw=g.random(5);a=int(np.lexsort((draw,d['score']))[-1])
  if mode=='random':a=int(draw.argmax())
  if mode=='passive':a=ref[j]['a']
  actual=y[j,a];uid=f'{slot}.{j}'
  tr.append(dict(uid=uid,a=a,x=h[a],forecast=d['result'],actual=actual,score=d['score'],draw=draw,w=d['w'],prior=prior[a],error=loss(d['result'][a],actual)))
  model.feedback(d,a,actual,uid)
  if mode in ('replay','forget','short'):
   if mode=='replay' and memory:
    u,v,motor,why=memory[int(g.integers(len(memory)))]
    model.feedback(model.candidates(m.predict(u),u),motor,v,why)
   if mode=='forget':
    i=int(g.integers(5));k=int(g.integers(20));model.count[i,k]*=.5;model.sum[i,k]*=.5
   if mode=='short':
    model.W*=.88;model.count*=.88;model.sum*=.88
   memory.append((h.copy(),actual,a,uid));memory=memory[-48:]
  last=a
 model.last=last;model.memory=memory
 return model,tr
def recovery(v):
 r=np.array([a['error'] for a in v]);ok=(r.reshape(-1,6).mean(1)<4)
 return next((6*(j+2) for j in range(len(ok)-1) if ok[j] and ok[j+1]),49)
def test15(n,m):
 novel=probe(n,'Z' if n>=142000 else 'C',m,891);prior=probe(n,'A',m,892)
 o={}
 for case in 'ABCDEFGH':
  scene=arrays(n,case,8,m);test=probe(n,case,m,893);q={}
  for mode in arms15:
   model=Rival(m,mode);model,tr=train(n,mode,model,m,scene,q.get('full',{}).get('log'),0)
   q[mode]=dict(log=tr,test=evaluate(model,test),novel=evaluate(model,novel),old=evaluate(model,prior),state=model.snapshot())
  assert np.array_equal(q['full']['novel']['p'],q['passive']['novel']['p'])
  o[case]=dict(x=scene[0],y=scene[2],oracle=scene[3],arms=q)
 return o
def metric15(d):
 out={}
 for mode in arms15:
  rows={}
  for k,b in d.items():
   v=b['arms'][mode];tr=v['log'];prior=b['arms']['frozen']['old']['mse']
   rows[k]=dict(test=v['test']['mse'],hidden=v['novel']['mse'],dependence=v['test']['depend'],old=v['old']['mse'],kept=float(v['old']['mse']<=prior*1.1),recovery=recovery(tr),late=np.mean([r['error'] for r in tr[-12:]]),priorMass=tr[-1]['w'][0],changes=len(v['state']['changes']))
  rows['shift']={k:np.mean([rows[c][k] for c in 'BCDEFGH']) for k in rows['A']};out[mode]=rows
 return out
def test19(n,m):
 phases='ACEDAC';data=[arrays(n,k,40+j,m) for j,k in enumerate(phases)]
 tests={k:probe(n,k,m,821) for k in set(phases)}
 out={}
 for mode in arms19:
  t=time.process_time();h=[]
  q=Rival(m,'noLong' if mode=='freezeGraph' else 'full' if mode=='short' else mode)
  for j,stream in enumerate(data):
   q,logs=train(n,mode,q,m,stream,None,j+1)
   h.append(dict(log=logs,probes={k:evaluate(q,v) for k,v in tests.items()},state=copy.deepcopy(q.snapshot()),storeBytes=len(encode([q.snapshot(),q.memory,q.sources]))))
  out[mode]=dict(phases=h,cpu=time.process_time()-t)
 return out
def metric19(d):
 out={}
 for mode,item in d.items():
  h=item['phases'];v=[x['probes'] for x in h]
  out[mode]=dict(final=v[5]['C']['mse'],old=v[5]['A']['mse'],forget=v[3]['A']['mse']-v[0]['A']['mse'],returnA=v[4]['A']['mse']-v[0]['A']['mse'],returnB=v[5]['C']['mse']-v[1]['C']['mse'],relapse=int(v[5]['C']['depend']>v[1]['C']['depend']),dependency=v[5]['C']['depend'],steps={str(i):recovery(a['log']) for i,a in enumerate(h)},bytes=h[-1]['storeBytes'],cpu=item['cpu'])
 return out

