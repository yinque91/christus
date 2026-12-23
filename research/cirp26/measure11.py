from effects11 import *
from collections import Counter
def measure():
 clone=inherited();base=Cortex.restore(ROOT/'runs/monitor20261216-233232/0009.after.npz')
 holdout=[]
 for seed in cfg['holdout']:
  for d,r in logged(D11/(str(seed)+'random')):
   holdout.append((pixels(d['image']),d['options'][d['choice']],tiles(pixels(r['after'])),d['id']))
 assert len(holdout)==10
 def score(b,role,seed):
  for pic,a,y,uid in holdout:
   m=copy.deepcopy(b);m.prepare(pic)
   p,_=m.predict(a)
   losses.append(dict(role=role,seed=seed,id=uid,mae=float(abs(p-y).mean()),forecast=p.tolist(),target=y.tolist()))
  return float(np.mean([r['mae'] for r in losses if r['seed']==seed and r['role']==role]))
 def codes(b,delay):
  codes=[]
  for pic,*_ in holdout:
   m=copy.deepcopy(b)
   for _ in range(delay):m.prepare(pic)
   codes.append(m.net.wire[V].ravel())
  return np.array(codes)
 def distinct(arr):return len({x.tobytes() for x in arr})
 early=codes(base,2);unique=distinct(np.array([p[0] for p in holdout]))
 losses=[];rows=[];diagnostics=[];stability=[];decisions=Counter()
 for seed in cfg['seeds']:
  results={};initial={}
  for role in ('legacy','contrast','random'):
   stream=list(logged(D11/(str(seed)+role)));assert len(stream)==cfg['per_arm']
   initial[role]=pixels(stream[0][0]['image'])
   if role=='contrast':
    passive=copy.deepcopy(base)
    for d,r in stream:
     m=Variant.restore(d['state']);pic=pixels(d['image']);m.prepare(pic)
     a=d['options'][d['choice']];ix,values,preds=m.select(d['options'])
     assert ix==d['choice'] and np.allclose(values,d['scores']) and np.allclose(preds[ix],d['predicted'])
     frozen=int(m.design(d['options'],clone.models).argmax())
     zero=int(m.design(d['options'],np.zeros_like(m.models)).argmax())
     decisions[a[0]]+=1
     diagnostics.append(dict(seed=seed,id=d['id'],index=d['index'],choice=ix,initial=frozen,neutral=zero,
        legacy=Cortex.select(m,d['options'])[0],changed=ix!=frozen,operation=a[0],real_change=r['change']))
     passive.prepare(pic);passive.learn([0,0,0],pixels(r['after']),r['seconds'],r['cpu'])
    results['passive']=score(passive,'passive',seed)
   end=Cortex.restore(stream[-1][1]['model']);results[role]=score(end,role,seed)
   if role=='contrast':
    late=codes(end,2)
    stability.append(dict(seed=seed,lag1=distinct(codes(end,1)),lag2=distinct(late),
      cosine=[float(unit(a)@unit(b)) for a,b in zip(early,late)]))
  results['initial_pixel_gap']={k:float(abs(v-initial['contrast']).mean()) for k,v in initial.items()}
  rows.append(dict(seed=seed,**results))
 mean={k:float(np.mean([r[k] for r in rows])) for k in ['legacy','contrast','passive','random']}
 count=sum(r['changed'] and r['index']>1 for r in diagnostics)
 median=float(np.median([x for r in stability for x in r['cosine']]))
 score11=mean['contrast']<min(mean[k] for k in ['legacy','passive','random'])
 out=dict(E11=score11,E12=count>0,E13=median>=.8 and all(r['lag2']==unique for r in stability) and distinct(early)==unique,
   MAE=mean,following_changed=count,median_cosine=median,input_arrays=unique,
   actions=decisions,eligible=score11 and count>0,distinct_early=distinct(early),
   versus_legacy=sum(r['choice']!=r['legacy'] for r in diagnostics))
 print(out,rows,flush=True)
 out.update(pairs=rows,controls=diagnostics,stability=stability,losses=losses)
 with (ROOT/'data/effects11.json').open('x') as f:json.dump(out,f,indent=1)
if __name__=='__main__':measure()
