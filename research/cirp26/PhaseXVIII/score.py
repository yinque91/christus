from measure import *
from math import comb
def stats(x):
 x=np.array(x);assert x.shape==(32,) and np.isfinite(x).all()
 a=int(sum(x>1e-12));b=int(sum(x< -1e-12));n=a+b
 p=min(1.,8*sum(comb(n,i) for i in range(min(a,b)+1))/2**n)
 sd=x.std(ddof=1);m=x.mean();u=2.04*sd/np.sqrt(len(x))
 return dict(mean=m,sd=sd,ci=[m-u,m+u],wins=a,losses=b,p4=p,raw=x)
def reg(X,Z,Y):
 # k,law,old history,individual,feature. Predict held-out pair; fit other skin only.
 n=len(X);out=[];q=np.zeros((n,n+1))
 for k in range(n):
  keep=np.arange(n)!=k
  a=X[keep].reshape(-1,X.shape[-1]);b=Y[keep].reshape(-1,2)
  test=Z[k].reshape(-1,Z.shape[-1]);mu=a.mean(0);a=a-mu
  hat=(test-mu)@np.linalg.solve(a.T@a+.1*np.eye(a.shape[-1]),a.T)+1/len(a)
  pred=(hat@b).reshape(Y[k].shape)
  out.append(pred)
  # MSE swap minus aligned; retain even response from asymmetric contacts.
  H=hat.reshape(2,-1,n-1,2,6)
  target=Y[k,1]-Y[k,0];diff=Y[keep,1]-Y[keep,0]
  q[k,-1]=np.einsum("umv,mvi,ui->",((H[1]-H[0])[:,:,1]+(H[1]-H[0])[:,:,0]),Y[keep].sum(1).reshape(n-1,6,2),target.reshape(6,2))/24
  q[k,:n][keep]=np.einsum('umv,mvi,ui->m',((H[1]-H[0])[:,:,1]- (H[1]-H[0])[:,:,0]),diff.reshape(n-1,6,2),target.reshape(6,2))/24
 pred=np.stack(out)
 loss=np.mean((pred-Y)**2,axis=(1,2,3,4))
 wrong=np.mean((pred[:,::-1]-Y)**2,axis=(1,2,3,4))
 assert np.max(abs(q.sum(1)-(wrong-loss)))<1e-9
 return loss,wrong,q,pred
def metric(delta):
 x=stats(delta.mean(1));x['domains']=delta.mean(0);x['passed']=bool(x['ci'][0]>0 and x['p4']<.05 and min(x['domains'])>0)
 return x
def decode(F,Y,keep=False):
 # F world,history,law,skin,domain,individual,h. Y world,history,domain,law,individual,xy
 Q=[];scores=[];pred=[]
 for j in range(3):
  y=Y[:,:,j].transpose(0,2,1,3,4)
  f=F[:,:,:,:,j].transpose(3,0,2,1,4,5)
  row=[reg(f[b],f[1-b],y) for b in range(2)]
  Q.append(np.mean([i[2] for i in row],axis=0));scores.append(np.mean([[i[0],i[1]] for i in row],axis=0));pred.append([i[3] for i in row])
 s=np.array(scores);d=(s[:,1]-s[:,0]).T
 r=metric(d);r.update(match=s[:,0].mean(),wrong=s[:,1].mean())
 rng=np.random.default_rng(251805);flips=rng.choice([-1.,1.],size=(10000,32))
 q=np.mean(Q,axis=0)
 refit=np.mean((flips@q[:,:-1].T+q[:,-1])*flips,axis=1)
 r.update(conditionalP=(1+sum(abs(flips@r['raw']/32)>=abs(r['mean'])))/10001,refitP=(1+sum(abs(refit)>=abs(r['mean'])))/10001)
 if keep:r.update(predictions=np.asarray(pred),matrix=q)
 return r
def behav(d):
 with np.load(d/'behavior.npz') as z:b=z['B'];a=z['A']
 # t,l,skin,j,test,frame,individual,channel
 metrics=dict(speed2=(b[...,2:4]**2).sum(-1).mean((-1,-2)),energy=b[...,4].mean((-1,-2)),distance=np.linalg.norm(b[..., -1,:,:2]-b[...,0,:,:2],axis=-1).mean(-1),motor=(a[...,:2]**2).sum(-1).mean((-1,-2)))
 return {m:np.stack([(x[:,0,:,:,0]+x[:,1,:,:,1]).mean(1)/2,(x[:,0,:,:,1]+x[:,1,:,:,0]).mean(1)/2],axis=-1) for m,x in metrics.items()},np.sqrt(np.mean((a[:,0]-a[:,1])**2,axis=(1,2,3,4,5,6)))
def readrow(k,r):
 d=loc(k,r)
 with np.load(d/'features.npz') as z:F=z['F']
 with np.load(d/'bank.npz') as z:Y=np.diff(z['Y'],axis=-2).squeeze(-2).mean(1)
 return F,Y,*behav(d)
def main():
 rows=[readrow(k,r) for k in range(32) for r in S]
 def shaped(arr):
  x=np.stack(arr);return x.reshape((32,2)+x.shape[1:])
 F,Y=map(shaped,zip(*[i[:2] for i in rows]))
 results={};archive=dict(Y=Y)
 for i,t in enumerate(T):
  result={}
  for m,a in enumerate(['full','weight','edges']):
   score=decode(F[:,:,i,:,:,m],Y,m==0)
   if not m:
    for key in ['predictions','matrix']:archive[key+str(t)]=score.pop(key)
   result[a]=score
  for name in rows[0][2]:
   z=shaped([r[2][name][i] for r in rows]).mean(1)
   result[name]=dict(**metric(z[:,:,1]-z[:,:,0]),match=z[:,:,0].mean(),wrong=z[:,:,1].mean())
  result['rmsAction']=np.mean([r[3][i] for r in rows]);results[str(t)]=result
  print(t,[(key,round(result[key]['mean'],8),result[key]['wins']) for key in ('full','speed2')])
 if not (D/'readout.npz').exists():npz(D/'readout.npz',**archive)
 return results
def record(name,result):
 p=P/name
 if p.exists():assert read(p)==json.loads(json.dumps(result,default=lambda x:x.tolist()))
 else:dump(p,result)
if __name__=='__main__':record('results.json',main())
