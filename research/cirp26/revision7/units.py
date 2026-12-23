from base7 import *
from revision7.revise import probe
from challenge6 import competing
def all7(n,m,cal=False):
 g=np.random.default_rng([n,84]);q=read('STRUCTURE_FORMATION_VI.json')
 idx=n%32;records=q['nodes'][idx];stream={}
 for case in ('A','C','D','E','G','H')+(() if cal else ('Z',)):
  e=probe(n,case,m,973);x,o,_,_,y=e
  stream[case]=(x.reshape(-1,20),y.reshape(-1,2))
 ix=pid(n);other=old(n+1);u=other.x*other.scale+other.mu
 a=m.x*m.scale+m.mu
 xx=np.vstack([r[0] for r in stream.values()]);yy=np.vstack([r[1] for r in stream.values()])
 pred=m.predict(xx);restored=m.predict(xx,'restored')
 assert np.array_equal(pred,restored)
 # Match number of retained nodes exactly. Random edge source and random threshold.
 from units6 import apply
 random=[]
 for t,node in enumerate(m.nodes):
  i,j=g.choice(20+t,2,replace=False)
  random.append([i,j,0.,0.])
 z=m.norm(xx);randomP=apply(z,random)@fit(apply(m.x,random),m.y)
 # ordinary feed-forward hidden layer trained by constructive residual search,
 # same proposal and refitting budget as the old 12-round procedure
 seq,w,values=competing(m.x,m.y,False)
 h=z.copy()
 for i,j in seq:h=np.column_stack((h,np.tanh(h[:,i]-h[:,j])))
 general=h@w
 baseline=m.predict(xx,'removed');cases={}
 for j,k in enumerate(stream):
  cut=slice(j*90,(j+1)*90)
  cases[k]={a:loss(p[cut],yy[cut]) for a,p in [('full',pred),('restored',restored),('removed',baseline),('random',randomP),('network',general)]}
 # New readout after equal interference, graph kept constant.
 interX=np.tile(stream['D'][0],(2,1));interY=np.tile(stream['D'][1],(2,1))
 def adjusted(nodes):
  return apply(z[:90],nodes)@fit(apply(np.vstack([m.x,m.norm(interX)]),nodes),np.vstack([m.y,interY]))
 after=adjusted(m.nodes)
 # foreign head fit on the recipient branch's own outcomes only
 test=probe(n+1,'A',other,974);x2=test[0].reshape(-1,20);y2=test[-1].reshape(-1,2)
 target=fit(other.x,other.y);ref=loss(other.norm(x2)@target,y2)
 items=[]
 for j,r in enumerate(records):
  if not r['passes']:continue
  node=m.nodes[j];assert max(node[:2])<20
  off=m.predict(xx,drop=j)
  source_z=m.norm(u);new=m.norm(x2)
  col=apply(source_z,[node])[:,-1];foreign=np.column_stack((other.x,col))
  alt=np.column_stack((other.norm(x2),apply(new,[node])[:,-1]))
  tr=loss(alt@fit(foreign,other.y),y2)
  provenance=m.trace[j];active=apply(z,m.nodes)[:,20+j]
  hist=m.features(m.x,'full')[:,j+20]
  knocked=m.features(m.norm(np.vstack([a,interX])),'full');knocked[:,20+j]=0
  testz=m.features(z[:90],'full');testz[:,20+j]=0
  ab=testz@fit(knocked,np.vstack([m.y,interY]))
  items.append(dict(index=j,node=node,born=[ix,144,j],beforeIds=f'raw6/main-{ix}.gz#training.ids',proposalCount=provenance['candidateCount'],calls=np.flatnonzero(active),firstRecorded=int(np.flatnonzero(hist)[0]) if np.any(hist) else None,firstUse='candidate evaluation round '+str(j),old=r,recipient=pid(n+1),foreignGain=ref-tr,afterGain=loss(ab,yy[:90])-loss(after,yy[:90]),gain={k:loss(off[90*i:90*(i+1)],stream[k][1])-cases[k]['full'] for i,k in enumerate(stream)},retained=True,why='frozen for assay'))
 return dict(cases=cases,nodes=items,x=xx,y=yy,p=pred,random=random,network=seq,fit=values,interference=loss(after,yy[:90]))
def metric18(d):
 return dict(cases=d['cases'],eligible=len(d['nodes']),interference=d['interference'],transplant=sum(x['foreignGain']>0 for x in d['nodes']),survive=sum(x['afterGain']>0 for x in d['nodes']))


