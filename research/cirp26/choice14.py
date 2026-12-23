from inherit14 import *
labels='REST PAUSE CONTINUE RECALL REEVALUATE QUERY PROBE PRACTICE SHELVE RELEASE'.split()
arms14='full original randomReplay frequency meta noSource shuffleSource shuffleTime noWrite randomPolicy repeat new assigned noEval decouple lifecycle randomQ randomRequest noQ noLink noRecord swap noFeedback freeze noLong clock'.split()
def feat(count,src,dist,err,conf,novel,mode):
 # No class labels. Counts from provenance and address use only.
 if mode in ('noSource','noLong'):src=0
 if mode=='meta':count=dist=err=conf=0
 return np.array([1.,np.tanh(np.log1p(count)),np.tanh(np.log1p(src)),dist,err,conf,novel,err*dist,novel*conf,err*np.tanh(count)])
def gain(pre,post,u,l):
 return float(np.mean((u@pre-l)**2)-np.mean((u@post-l)**2))
class Evaluator:
 def __init__(self):self.inv=np.eye(10);self.w=np.zeros((10,2));self.n=0
 def learn(self,x,y):
  v=self.inv@x;k=v/(1+x@v)
  self.w+=np.outer(k,[y,np.sign(y)*.5]-x@self.w)
  self.inv-=np.outer(k,v);self.n+=1
def warm(data,src,mode,ix):
 q,m,r,u,l,H,A=data;v=Evaluator();rr=Router()
 if mode=='noLong':return v
 for b,j in enumerate(ix[:-1]):
  pre=rr.W.copy();e=l[j]-u[j]@pre
  rr.update(u[j],l[j]);k=ix[b+1]
  x=feat(0,np.sum(src[ix[:b]]==src[j]),np.std(u[j]@pre),np.linalg.norm(e),np.std(l[j]),1,mode)
  v.learn(x,gain(pre,rr.W,u[k],l[k]))
 return v
def prepare(data,mode,g):
 src=data[0].sources.copy();ix=np.arange(len(src))
 if mode=='shuffleSource':g.shuffle(src)
 if mode=='shuffleTime':g.shuffle(ix)
 return src,Port(data,ix),warm(data,src,mode,ix)
def choices(port,c,trace,Q,mode):
 activeQ=Q is not None and Q['active']
 sticky=mode in ('original','lifecycle')
 tag,j,s=port.select(c,trace,Q['pair'] if activeQ and sticky else None)
 M=len(port.u);ii=[0,1,2,3+s[3:3+M].argmax(),3+M+s[3+M:3+2*M].argmax(),3+2*M+s[3+2*M:6+2*M].argmax()]
 ii+=list(range(6+2*M,len(s)))
 options=[(port.tags[k],int(port.items[k])) for k in ii];scores=list(s[ii])
 if mode not in ('original','decouple','noQ') and activeQ:
  x=codes(c)-port.base
  for name,key in [('SHELVE',trace-port.questions[Q['pair']]),('RELEASE',trace+port.questions[Q['pair']])]:
   scores.append(key@(2*x-key));options.append((name,Q['pair']))
 return options,np.array(scores)
def session(data,prep,donor,mode,seed,act,N):
 q,m,r,u,l,H,A=data;src,port,initial=prep
 v=copy.deepcopy(donor if mode=='swap' else initial)
 c=copy.deepcopy(q.c);W=r.W.copy();P=r.P.copy();g=np.random.default_rng(seed)
 trace=np.array(q.end['trace']);drive=q.end['drive'];drive=None if drive is None else np.array(drive)
 if c.step_index>5253:drive=None
 Q=None;seq=0
 if q.end['query']!=None and mode!='noQ':Q=dict(id=0,pair=q.end['query'],active=True)
 counts=np.zeros(len(u),int);seen=np.zeros(8,int)
 for e in q.end['events']:
  if mem(e):counts[e[1]]+=1;seen[src[e[1]]]+=1
 if mode=='noLong':counts*=0;seen*=0
 history=[];pending=[];samples=[];snap=[];trajectory=[];last=next((x[1] for x in reversed(q.end['events']) if mem(x)),0)
 for t in range(N):
  trajectory.append(np.r_[c.h,c.c])
  if mode!='freeze':c.step(drive)
  drive=None;opt,s=choices(port,c,trace,Q,mode)
  opt0=opt.copy();raw=s.copy();qpre=copy.copy(Q)
  if mode in ('randomReplay','frequency','repeat','assigned'):
   a=int(g.integers(len(u))) if mode=='randomReplay' else int(counts.argmax()) if mode=='frequency' else last if mode=='repeat' else t%len(u)
   for k in (3,4):opt[k]=(opt[k][0],a)
  features=[];rel=[]
  linked=Q and Q['active'] and mode not in ('noLink','decouple','original','lifecycle')
  for k,(name,j) in enumerate(opt):
   if k in (3,4):
    pred=u[j]@W;f=feat(counts[j],seen[src[j]],np.std(pred),np.linalg.norm(l[j]-pred),np.std(l[j]),0,mode)
   elif name in ('PROBE','PRACTICE'):
    ids=A==j
    y=port.contrast[ids,Q['pair']] if linked else l[ids].std(1)
    spread=np.mean(np.abs(y)) if len(y) else 0.
    f=feat(0,0,spread,spread,spread,1,mode)
   else:f=np.zeros(10)
   features.append(f);rel.append(float(f[5]))
  F=np.stack(features);preds=F@v.w
  preds[3]=0
  if mode not in ('original','decouple','lifecycle','noEval'):
   s+=np.std(s)*preds[:,0]
  if mode=='noQ':s[5]=-1e30
  k=int(s.argmax())
  if mode=='randomPolicy':k=int(g.integers(len(opt)))
  if mode=='randomRequest' and opt[k][0] in ('PROBE','PRACTICE'):k=int(g.integers(6,16))
  if mode=='new':k=11+t%5
  if mode=='clock' and t%4==0:k=4
  if mode=='assigned':k=4
  name,j=opt[k];before=W.copy();key=None;ob=None;learn=[];item=None
  if name in ('RECALL','REEVALUATE'):
   item=[int(counts[j]),int(seen[src[j]]),int(src[j])]
   counts[j]+=1;seen[src[j]]+=1;last=j;key=port.keys[j]
   if name=='REEVALUATE' and mode!='noWrite':W+=np.outer(port.step[j],l[j]-u[j]@W)
  if name=='CONTINUE':key=trace+trace@port.transition
  if name=='QUERY':
   if mode=='randomQ':j=int(g.integers(3))
   if not Q or Q['pair']!=j:
    seq+=1;Q=dict(id=seq,pair=j,active=True)
   Q['active']=True;key=port.questions[j]
  if name=='SHELVE':Q['active']=False
  if name=='RELEASE':Q=None
  if name in ('PROBE','PRACTICE'):
   source,x,views,y,loss=act(t,j)
   # Delayed credit uses only this action's observed outcome; never test-set labels.
   for slot,fx,b,d in pending:
    change=gain(b,d,x,loss);learn.append([slot,change])
    if mode!='noRecord':v.learn(fx,change)
   pending=[]
   est=x@W;z=P@x;b=z/(1+x@z)
   if mode!='noWrite':W+=np.outer(b,loss-est);P-=np.outer(b,z)
   ob=[source,x,views,y,loss,est,int(est.argmin())]
   seen[source]+=1
   key=(loss-est)@port.questions
  if name in ('REEVALUATE','PROBE','PRACTICE'):pending.append((t,F[k],before,W.copy()))
  if key is not None:
   trace=key.copy()
   if mode!='noFeedback' or name not in ('RECALL','REEVALUATE'):drive=feedback(c,key)
  history.append([name,j,qpre,copy.copy(Q),item,ob,learn,preds[k],F[k],float(s[k]),opt0[int(raw.argmax())],float(np.linalg.norm(W-before)),v.n])
  snap.append(W.copy())
 trajectory.append(np.r_[c.h,c.c])
 return dict(events=history,W=snap,end=dict(P=P,trace=trace,drive=drive,query=Q,seq=seq,counts=counts,seen=seen,evaluator=vars(v),pending=pending,step=c.step_index,h=trajectory[-1],last=last,rng=g.bit_generator.state)),np.asarray(trajectory)

