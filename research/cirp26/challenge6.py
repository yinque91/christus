"""Independent environment confirmation, using frozen graphs with no feedback to formal runs."""
from base6 import *
from units6 import Graph,fit,loss
from practice6 import row,options,explore,incident
from world2 import draw,Bench
from formation import sight
import sys
def competing(z,y,product):
 # Same # ordered numeric pair proposals, prefix validation and ridge solves.
 seq=[];k=len(z)*3//4;values=[loss(z[k:]@fit(z[:k],y[:k]),y[k:])]
 for step in range(12):
  j,l=np.where(~np.eye(z.shape[1],dtype=bool))
  w=fit(z[:k],y[:k]);r=y[:k]-z[:k]@w
  h=z[:,j]*z[:,l] if product else np.tanh(z[:,j]-z[:,l])
  rank=((h[:k].T@r)**2).sum(1)/(1+(h[:k]**2).sum(0))
  idx=int(np.argmax(rank));seq.append([j[idx],l[idx]])
  z=np.column_stack([z,h[:,idx]]);values.append(loss(z[k:]@fit(z[:k],y[:k]),y[k:]))
 best=int(np.argmin(values));return seq[:best],fit(z[:,:20+best],y),values
def test(n,d):
 tr=d['training'];z=tr['graph']
 m=Graph.__new__(Graph);m.__dict__.update(z)
 for key in ['x','y','mu','scale','proj']:setattr(m,key,np.asarray(z[key]))
 m.coef={k:np.asarray(v) for k,v in m.coef.items()}
 extra={k:competing(m.x,m.y,k=='product') for k in ('product','generic')}
 out={}
 for layout in (1,2):
  g=np.random.default_rng([n,4298,layout]);xs=[];ys=[];last=0
  for j in range(64):
   b=Bench(pairid(n),layout,n*3100+j+203)
   b.sample();center=b.truth['p'];drift=b.truth['v']
   params=(layout,4,int(b.args[2]),22)
   pic=draw(center,*params);old=draw(center-drift,*params)
   x=sight(pic);features=np.r_[x,x[:2]-sight(old)[:2]]
   a=int(g.integers(5));eff=b.truth['effects'][a]
   accel=np.round(.3*drift) if layout==1 else np.array([1,-1])*np.sign(drift)
   post=draw(center+b.truth['free']+eff+accel,*params)
   xs.append(row(features,a,last));ys.append(sight(post)[:2]-x[:2]);last=a
  x=np.array(xs);y=np.array(ys)
  preds={a:m.predict(x,a) for a in ['full','removed','restored','random','parameter','general']}
  for k,(seq,w,_) in extra.items():
   h=m.norm(x)
   for i,j in seq:h=np.column_stack((h,h[:,i]*h[:,j] if k=='product' else np.tanh(h[:,i]-h[:,j])))
   preds[k]=h@w
  deletes=np.array([m.predict(x,drop=j) for j in range(len(m.nodes))])
  out[str(layout)]=dict(x=x,y=y,pred=preds,deletes=deletes)
 # New intervention episodes, two matched initial roles. Each knockout reselects actions.
 docs=[]
 class Ablated:
  def __init__(self,k):self.k=k
  def predict(self,x,a):return m.predict(x,a,drop=self.k)
 for j in range(4):
  for kind in ('A','D'):
   pair,a,table,rc=incident(n,40+j,kind,j)
   record=[]
   for idx in [None]+list(range(len(m.nodes))):
    log=explore(pair,a,lambda t,b:(table[t][b],rc[t][b]),Ablated(idx),np.random.default_rng([n,817,j]),'A')
    record.append(log)
   docs.append(dict(kind=kind,j=j,logs=record))
 return dict(n=n,scenes=out,more=extra,records=docs)
if __name__=='__main__':
 cfg=verify('PROTOCOL_VI.json');file='challenge_protocol6.json'
 if 'freeze' in sys.argv:
  freeze(['challenge6.py','units6.py','practice6.py','base6.py','PROTOCOL_VI.json'],file,dict(seeds=cfg['seeds'],main=sha(root/'PROTOCOL_VI.json'),test='All units. Both fresh 64-frame environments must independently show lower MSE vs leave-one-out, plus original screen, a changed executed action in new 8 episodes, and lower pooled loss vs refit, random and generic matched search. Robustness additionally vs product family. Descriptive screens only, no multiple testing claims. Do not overwrite primary.'))
 else:
  guard=lock6()
  for n in verify(file)['seeds']:
   safe()
   if (root/f'raw6/challenge-{n}.idx').exists():get('challenge',n);continue
   archive('challenge',n,test(n,get('main',n)));print(n,flush=True)

