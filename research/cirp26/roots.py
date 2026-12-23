from study import *
from inherit import S
from collections import Counter
from statistics import mean
def investigate():
 seedrows=[];freq=Counter()
 for f in sorted((S/'formal').glob('*.json')):
  info=read(f);seed=info['seed'];p=S/'formal'/info['file'];assert sha(p)==info['sha256']
  with zipfile.ZipFile(p) as z:
   rows=[];preds=[]
   for t in range(8):
    k=f'{seed}/A/{t}'
    h=json.loads(z.read(k+'.before.json'));r=json.loads(z.read(k+'.after.json'))
    with np.load(io.BytesIO(z.read(f'A{t}.npz'))) as old:
     w=old['world.weights'];keys=old['mem.keys'];steps=old['mem.steps'];v=old['mem.values']
     if t:
      assert np.array_equal(h['frame'],last)
      key=unit(old['net.z'][V]+old['net.z'][R]+old['net.z'][K]);assert steps[(keys@key).argmax()]==h['retrieval']
     freq[int(old['cycle'])-h['retrieval']]+=1
     z0=np.array(h['latent']);base=np.r_[z0[K],z0[W],z0[A],z0[B][:4],z0[C][:4],z0[V][:4]]
     now=tiles(np.array(h['frame'])/255.);y=np.array(r['actual'])
     x=np.r_[1,base,np.zeros(14),now.mean()]
     def delta(act):
      a=effector(act)
      return np.r_[a,a*(1+np.tanh(base[:7]+z0[R][:7]))]@w[49:63]
     direct=delta(h['action'])
     pred=lambda d:np.clip(now+x@w+d,0,1)
     assert np.max(abs(pred(direct)-h['policy']['preds'][h['chosen']]))<1e-10
     last=r['frame'];loss=lambda m:mae(m,y)
     vals=r['revision']
     if vals:preds.append([mean(q[key] for q in vals) for key in ['pooled_loss','context_loss','mixture_loss']])
     rel=v[np.where(steps==h['retrieval'])[0][0]]
     rows.append(dict(correct=loss(pred(direct)),no_action=loss(pred(0)),lag=loss(pred(delta(previous))) if t else None,
        permuted=loss(pred(delta(h['options'][(h['chosen']+1)%17]))),magnitude=float(abs(direct).mean()),actual=loss(now),
        unrelated_picture=loss(rel),overlap=len(vals),positive=int(loss(pred(direct))<loss(pred(0))),
        velocity_alignment=float((y-now)@direct)))
     previous=h['action']
   seedrows.append(dict(seed=seed,rows=rows,losses=preds))
 aggregate={k:mean(a[k] for s in seedrows for a in s['rows'] if a[k]!=None) for k in rows[0]}
 ans=dict(regression=aggregate,brier_event_mean=np.mean([p for s in seedrows for p in s['losses']],axis=0).tolist(),retrieval_lag=freq)
 write(ROOT/'root_evidence.json',dict(**ans,observations=seedrows));print(ans)
if __name__=='__main__':investigate()

