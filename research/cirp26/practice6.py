from base6 import *
from units6 import Graph,propose,fit,loss,apply
from world2 import Bench,draw
from formation import sight
from inquiry3 import sense
domains=['fresh','permutation','identity','position','scale','noise','delay','reversal','composition','transfer','interference']
methods=['full','parameter','fixed','random','general','removed','restored']
def row(x,a,last):
 return np.r_[x[:10],np.eye(5)[a],np.eye(5)[last]]
def options(x,last):return np.stack([row(x,a,last) for a in range(5)])
def practice(n,parent):
 p,s=copy.deepcopy(parent);bank=p.bank
 xs=[];ys=[];records=[];last=0
 for x,a,y in zip(bank.x,bank.act,bank.y):
  xs.append(row(x,a,last));ys.append(y);last=a
 ids=list(bank.ids)
 for t in range(96):
  b=Bench(pairid(n),0,n*1000+t);pair=b.sample();o=p.observe(pair)
  h=o[4];a=o[5];uid=f'{n}/learn/{t}';ids.append(uid)
  post=b.apply(a);before=p.b.reg.project().copy();y,_,_=p.accept(o,a,post,uid)
  xs.append(row(o[1],a,last));ys.append(y);last=a
  records.append(dict(t=t,action=a,score=h['score'],prediction=h['pred'],actual=y,error=y-h['pred'][a],state=[before,p.b.reg.project()],attention=p.b.attention,retrieved=p.b.retrieved,support=o[6],params=p.b.params()))
 model=Graph(np.array(xs),np.array(ys),n)
 return model,dict(ids=ids,events=records,graph=vars(model),birth=len(xs),parent=pairid(n))
def samples(n,i,howmany):
 name=domains[i];g=np.random.default_rng([n,i,643]);xs=[];ys=[];last=0
 for j in range(howmany):
  layout={'composition':1,'transfer':2,'noise':3}.get(name,0)
  b=Bench(pairid(n),layout,n*1000+1000+i*200+j);pair=b.sample()
  a=int(g.integers(5));cmd=last if name=='delay' else a
  eff=b.truth['effects'][cmd]
  if name in ('reversal','interference'):eff=-eff
  if name=='composition':eff=(eff+b.truth['effects'][last])*.6
  pos=b.truth['p']
  if name=='position':
   shift=np.array([12,-4]);pos=pos+shift;pair=np.stack([draw(pos-b.truth['v'],*b.args),draw(pos,*b.args)])
  post=draw(pos+b.truth['free']+eff,*b.args)
  if name=='noise':
   pair=np.clip(pair.astype(float)+g.normal(0,2,pair.shape),0,255).astype('uint8')
   post=np.clip(post.astype(float)+g.normal(0,2,post.shape),0,255).astype('uint8')
  x=sense(pair[None])[0];xs.append(row(x,a,last));ys.append(sight(post)[:2]-x[:2]);last=a
 x=np.stack(xs);shift=x.copy()
 if name=='permutation':shift=x[:,g.permutation(x.shape[1])]
 if name=='identity':
  # visible option identities remapped, including temporal register
  idx=g.permutation(5);shift[:,10:15]=x[:,10+idx];shift[:,15:]=x[:,15+idx]
 if name=='scale':shift=x*g.uniform(.4,2.,x.shape[1])
 return x,shift,np.asarray(ys)
def realign(a,b,x):
 # Only paired unlabeled sensory observations are available.
 u=a/np.maximum(1.e-10,np.linalg.norm(a,axis=0));v=b/np.maximum(1.e-10,np.linalg.norm(b,axis=0))
 k=np.argmax(u.T@v,axis=1);match=b[:,k]
 ratio=(match*a).sum(0)/np.maximum(1.e-10,(match*match).sum(0))
 return x[:,k]*ratio,k,ratio
def transfer(n,m):
 out={};inter,_,ty=samples(n,10,160)
 for i,name in enumerate(domains):
  x,b,y=samples(n,i if i!=10 else 0,64);z=b
  align=None
  if i in (1,2,4):
   z,k,r=realign(x[:24],b[:24],b);align=[x[:24],b[:24],k,r]
  ids=np.arange(36,64);pred={};curves={};choices={};abl=[]
  menus=np.tile(z[ids,None,:],(1,5,1));menus[:,:,10:15]=np.eye(5)
  for a in methods:
   h=m.features(m.norm(z),a);key='full' if a in ('removed','restored') else a
   w=m.coef[key]
   if a=='removed':h[:,m.width:]=0
   if i==10:
    # keep the induced graph and original readout; expose a copy to competing experience
    hz=m.features(m.norm(inter),a)
    if a=='removed':hz[:,m.width:]=0
    w=fit(np.vstack([m.features(m.x,a),hz]),np.vstack([m.y,ty]))
   pred[a]=h[ids]@w
   curves[a]=[loss(pred[a],y[ids])]
   for count in [4,12]:
    train=h[24:24+count]
    adj=fit(train,y[24:24+count]-train@w)
    curves[a].append(loss(h[ids]@(w+adj),y[ids]))
   hm=m.features(m.norm(menus.reshape(-1,20)),a)
   if a=='removed':hm[:,m.width:]=0
   forecasts=(hm@w).reshape(-1,5,2)
   choices[a]=np.argmax(np.sum((forecasts-forecasts.mean(1,keepdims=True))**2,2),1)
  if i!=10:abl=[loss(m.predict(z[ids],drop=j),y[ids]) for j in range(len(m.nodes))]
  assert np.array_equal(pred['full'],pred['restored'])
  out[name]=dict(inputs=z,truth=y,pred=pred,curves=curves,choices=choices,removeOne=abl,align=align,unaligned=loss(m.predict(b[ids]),y[ids]),calls=m.features(m.norm(z[ids]),'full')[:,m.width:])
 out['interference']['conflict']=[inter,ty]
 return out
def incident(n,j,kind,domain):
 # Hidden role only selects environmental dynamics. Same pair for A/D and G twins.
 g=np.random.default_rng([n,j,domain,372]);b=Bench(pairid(n),domain,n*10000+j+200)
 pair=b.sample();a=int(g.integers(1,5));eff=b.truth['effects'];constant=eff[a].copy()
 table=[];receipts=[]
 for t in range(4):
  frame=[];rc=[]
  for act in range(5):
   ok=(kind!='C' and not (t and domain==1 and g.random()<.14))
   cmd=act if ok else 0
   d=eff[cmd] if kind in ('A','G1','G0') else constant if kind=='D' else eff[0]
   if domain==2 and t==1:d=eff[a] if kind in ('A','D','G0','G1') else eff[0]
   if domain==3 and t==3:d=eff[0] if kind=='A' else eff[cmd] if kind=='D' else d
   noise=g.integers(-1,2,2) if t and domain else np.zeros(2)
   frame.append(draw(b.truth['p']+b.truth['free']+d+noise,*b.args));rc.append(int(ok))
  table.append(frame);receipts.append(rc)
 return pair,a,table,receipts
def explore(pair,start,observe,m,rng,arm,yoke=None):
 x=sense(pair[None])[0];counts=np.zeros(5);a=start;last=0;post=.5;log=[];previous=None
 for t in range(4):
  menu=options(x,last)
  pred=m.predict(menu,'removed' if arm=='minus' else 'full')
  if arm=='F':pred=np.broadcast_to(x[8:10],(5,2))
  score=propose(pred,post,counts)
  rnd=rng.random(5)
  if t:
   val=score
   if arm=='B':val=rnd
   if arm=='C':val=np.eye(5)[yoke[t]['a']]
   if arm=='D':val=-counts
   a=int(np.lexsort((rnd,val))[-1])
  frame,ok=observe(t,a);obs=sight(frame)[:2]-x[:2]
  if not t:first=obs;initial=pred[a];alt=obs
  cmd=a if ok else 0
  # competing predictive models: conditional on intervention vs shared event offset
  f=pred[cmd];hyp=np.array([f,alt])
  if t==0:hyp[1]=first
  err=np.sum((hyp-obs)**2,axis=1)
  if arm not in ('E','F'):
   # shared first frame supplies an anchor, no labels fitted
   logit=np.log(post/(1-post))+.5*(np.log1p(err[1]/4)-np.log1p(err[0]/4))
   post=1/(1+np.exp(-np.clip(logit,-20,20)))
  counts[a]+=1
  log.append(dict(a=a,receipt=ok,p=post,y=obs,hyp=hyp,err=err,score=score,forecast=pred,tie=rnd,cost=1+int(a!=0)))
  last=a
 return log
def identify(n,m):
 records=[]
 for dom in range(4):
  for j in range(3):
   for k in ['A','B','C','D','G0','G1']:
    pair,start,table,rc=incident(n,j,k,dom)
    def observe(t,a):return table[t][a],rc[t][a]
    runs={}
    for arm in ['A','B','C','D','E','F','minus']:
     runs[arm]=explore(pair,start,observe,m,np.random.default_rng([n,dom,j,471]),arm,runs.get('A'))
    records.append(dict(domain=dom,j=j,kind=k,start=start,runs=runs))
 return records
