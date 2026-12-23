from score import *
def growing():
 assert fingerprints()==read(P/'freeze.json')['files']
 f=read(P/'testfreeze.json');assert f['code']==digest(P/'measure.py') and f['parent']==digest(P/'freeze.json')
 count=0;stepcount=0;initial=[];changes=[]
 for k in range(32):
  for r in S:
   d=loc(k,r);src=ancestor(k,r)
   for l in S:
    for b in S:
     q=label(l,b)
     with np.load(d/f'{q}_512.npz') as z:
      assert np.array_equal(z['core.steps'],src.d.core.steps+512)
      assert all(len(np.unique(src.d.core.post*200+e))==4708 for e in z['core.pre'])
      changes.append(np.mean(np.sum(z['core.pre']!=src.d.core.pre,axis=1)))
     count+=1
   # One restart per ancestral state, balanced across factor cells
   q=label(S[k%2],r);h=Scene.restore(d/f'{q}_384.npz');h.w.law=h.w.skin=0
   with np.load(d/f'{q}_512_log.npz') as f:
    keys=('z','h','a','body','ledger')
    records={key:f[key][:4] for key in keys}
    for i in range(4):
     a=h.step()
     for key in keys:assert np.array_equal(records[key][i],a[key])
     stepcount+=1
 # Counterfactual fixtures: world law invisible until motor acts; skin absent from physics
 x=Scene([0,1,2],777,law=-1,skin=-1)
 y=Scene([0,1,2],777,law=1,skin=-1)
 z=Scene([0,1,2],777,law=-1,skin=1)
 for i in range(12):
  assert np.array_equal(x.b.sense(x.w),y.b.sense(y.w))
  for h in (x,y,z):h.w.step(np.zeros((3,7)),np.zeros(3))
  assert np.array_equal(x.w.x,z.w.x)
 a=np.zeros((3,7));a[:,0]=.5
 for h in (x,y,z):h.w.step(a,np.zeros(3))
 assert np.array_equal(x.w.v,z.w.v) and not np.array_equal(x.w.v,y.w.v)
 return dict(episodes=count,resumeSteps=stepcount,slotDiff=np.mean(changes))
def evaluation():
 res=read(P/'results.json');predErr=[];act=[];reversedScores=[]
 with np.load(D/'readout.npz') as z:ref=dict(z)
 fs=[];ys=[]
 for k in range(32):
  actrow=[]
  for r in S:
   d=loc(k,r)
   with np.load(d/'features.npz') as z:fs.append(z['F'])
   with np.load(d/'bank.npz') as z:
    w=z['Y'];ys.append((w[:,:,:,: ,1,:]-w[:,:,:,:,0,:]).mean(1))
   with np.load(d/'behavior.npz') as z:
    v=z['B'][...,2:4];actrow.append([np.mean([np.mean(v[i,l,:,:,1-l]**2)*2-np.mean(v[i,l,:,:,l]**2)*2 for l in (0,1)]) for i in (0,1)])
  act.append(np.mean(actrow,axis=0))
 F=np.asarray(fs).reshape(32,2,2,2,2,3,3,3,200)
 Y=np.asarray(ys).reshape(32,2,3,2,3,2)
 assert np.array_equal(Y,ref['Y'])
 signs=np.random.default_rng(607).choice([-1,1],32)
 for i,t in enumerate(T):
  assert np.allclose(np.array(act)[:,i],res[str(t)]['speed2']['raw'],atol=1e-14,rtol=0)
  diff=[]
  for k in range(32):
   keep=np.arange(32)!=k;row=[]
   for j in range(3):
    y=Y[:,:,j].transpose(0,2,1,3,4).copy()
    y[signs<0]=y[signs<0,::-1]
    for skin in (0,1):
     X=F[:,:,i,:,skin,0,j].transpose(0,2,1,3,4)[keep].reshape(-1,200)
     Z=F[k,:,i,:,1-skin,0,j].transpose(1,0,2,3).reshape(-1,200)
     Z=Z-X.mean(0);X-=X.mean(0)
     coeff=(Z@X.T)@np.linalg.inv(X@X.T+.1*np.eye(len(X)))
     def predict(labels):
      u=labels.reshape(-1,2);return (coeff@(u-u.mean(0))+u.mean(0)).reshape(2,2,3,2)
     truth=predict(Y[keep,:,j].transpose(0,2,1,3,4))
     predErr.append(np.max(abs(truth-ref['predictions'+str(t)][j,skin,k])))
     h=predict(y[keep]);row.append(np.mean((h[::-1]-y[k])**2)-np.mean((h-y[k])**2))
   diff.append(np.mean(row))
  mat=ref['matrix'+str(t)]
  reversedScores.append(np.max(abs(diff-signs*(mat[:,:-1]@signs+mat[:,-1]))))
 assert max(predErr+reversedScores)<1e-9
 return dict(predictionError=max(predErr),permutationError=max(reversedScores),folds=len(predErr))
if __name__=='__main__':
 name=sys.argv[1];assert name in ['growing','evaluation']
 result=globals()[name]();record(name+'.json',result);print(result)

