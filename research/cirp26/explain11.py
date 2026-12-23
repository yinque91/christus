"""Post-hoc diagnostics only. No new action, subject mutation, or benchmark replacement."""
from effects11 import *
from collections import Counter
class Blind(Cortex):
 def feature(self,a):
  f=super().feature(a);f[49:63]=0
  return f
 def learn(self,a,image,cost=0.,effort=0.):
  loss=super().learn([0,0,0],image,cost,effort)
  self.body.fill(0)
  return loss
def run():
 examples=[];waits=[];summary=[];ids=set()
 for seed in cfg['holdout']:
  for d,r in logged(D11/(str(seed)+'random')):
   examples.append((pixels(d['image']),tiles(pixels(r['after'])),d['options'][d['choice']],d['id']))
 for seed in cfg['seeds']:
  b=Blind.restore(ROOT/'runs/monitor20261216-233232/0009.after.npz')
  b.body.fill(0)
  for d,r in logged(D11/(str(seed)+'contrast')):
   before=pixels(d['image']);after=pixels(r['after']);a=d['options'][d['choice']]
   b.prepare(before);b.learn(a,after,r['seconds'],r['cpu'])
   m=Variant.restore(d['state']);m.prepare(before)
   opts=d['options'];scores=m.design(opts,m.models)
   keys=sorted({tuple(x) for x in opts});assert len(keys)==len(opts)
   # Compare uniformly averaging proposals vs first averaging within primitive.
   delta=np.einsum('ai,mij->maj',np.array([m.feature(x) for x in opts]),m.models)
   per=[np.mean(delta[:,[j for j,a in enumerate(opts) if a[0]==k]],axis=1) for k in sorted({a[0] for a in opts})]
   avg=np.mean(per,axis=0)
   alt=np.mean(np.var(delta-avg[:,None],axis=0)*m.attention,axis=1)
   idx=d['choice'];assert idx==scores.argmax()
   waits.append(dict(seed=seed,id=d['id'],index=d['index'],candidate_count=len(opts),chosen=a[0],equal_group=int(opts[alt.argmax()][0]),wait_score=scores[0],best_motor=max(scores[1:]),real_change=r['change']))
  losses=[]
  for image,target,a,uid in examples:
   probe=copy.deepcopy(b);probe.prepare(image)
   pred=probe.predict(a)[0]
   assert np.array_equal(pred,probe.predict([0,0,0])[0])
   losses.append(float(abs(pred-target).mean()))
  summary.append(dict(seed=seed,mae=float(np.mean(losses)),losses=losses))
 passive=float(np.mean([r['mae'] for r in summary]))
 out=dict(fully_masked=passive,by_seed=summary,waits=sum(v['chosen']==0 for v in waits),balanced_waits=sum(v['equal_group']==0 for v in waits),
   wait_to_action=sum(v['chosen']==0 and v['equal_group']!=0 for v in waits),scores=waits)
 print(passive,out['waits'],out['balanced_waits'],out['wait_to_action'])
 with (ROOT/'data/diagnosis11.json').open('x') as f:json.dump(out,f,indent=1)
if __name__=='__main__':run()
