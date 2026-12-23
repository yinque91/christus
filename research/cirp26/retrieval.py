"""Secondary current-cue intervention. Replays only the new arm on frozen sensory streams."""
from capacity import *
from collections import Counter
class Current(Lab):
 def prepare(self,pic,learn=True,**kw):
  # Local, read-only preview. No next frame, no update, and no recalled value.
  if M in self.off:return super().prepare(pic,learn,**kw)
  n=self.net
  x=tiles(pic)-self.previous+tiles(pic)-.5
  visual=np.tanh(n.enc[V]@x)
  query=visual+n.z[R]+n.z[K]
  v,i=self.mem.recall(query)
  # Supply the selected episode exactly once. Preserve the original key writer.
  self.mem.recall=lambda _: (v,i)
  try:super().prepare(pic,learn,**kw)
  finally:del self.mem.recall
def main():
 verify();root=ROOT/'cue';root.mkdir(exist_ok=True)
 lockfile=(root/'single.lock').open('a+b');msvcrt.locking(lockfile.fileno(),msvcrt.LK_NBLCK,1)
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 prior=ROOT/'capacity';cfg=read(prior/'protocol.json');seal=root/'protocol.json'
 if not seal.exists():write(seal,dict(time=time.time(),parent=sha(prior/'summary.json'),script=sha(Path(__file__)),scope='post hoc, new cue vs stored FIFO only, 32 streams fixed. Report lag>1, new and old MAE, repeated IDs, readout without M, no outcome tuning.'))
 assert read(seal)['script']==sha(Path(__file__))
 base,core,rows=parents();old=[r[1:4] for r in rows[:8]]
 results=[];counts=Counter();old_counts=Counter()
 for seed in cfg['seeds']:
  check()
  while (ROOT/'PAUSE').exists():check();time.sleep(1)
  p=root/f'{seed}.json'
  if p.exists():
   obj=read(p);results.append(obj['metrics']);counts.update(obj['lags']);old_counts.update(obj['previous']);continue
  b=copy.deepcopy(base);b.__class__=Current;c=copy.deepcopy(core)
  previous=read(prior/f'{seed}.json');archive=prior/previous['path'];assert sha(archive)==previous['sha']
  with zipfile.ZipFile(archive) as z:
   h=json.loads(z.read('fifo.json'))
   with np.load(io.BytesIO(z.read('stimuli.npz'))) as a:
    frames=a['frames']/255.;actions=a['actions'].tolist();costs=a['costs']
  examples=[r[:3] for r in stream(seed+800000,8)]
  trace=[];lags=[];was=[];ids=set()
  for t,(act,cost) in enumerate(zip(actions,costs)):
   b.prepare(frames[t]);pred=b.predict(act)[0]
   lags.append(int(b.cycle-b.retrieved));was.append(int(b.cycle-h[t]['recall']));ids.add(b.retrieved)
   record=dict(t=t,recall=b.retrieved,action=act,pred=pred.tolist(),wire=digest([b.net.wire]),before=b.params())
   b.learn(act,frames[t+1],1.,cost);corestep(c,b)
   record['after']=b.params();trace.append(record)
  assert len(trace)==128 and min(lags)>0 and not blocked
  ctrl=copy.deepcopy(b);ctrl.off=(M,)
  vals=dict(old=mean(probe(b,old)),new=mean(probe(b,examples)),old_noM=mean(probe(ctrl,old)),new_noM=mean(probe(ctrl,examples)),
   new_delta=mean(probe(b,examples))-previous['summary']['fifo']['new128'],old_delta=mean(probe(b,old))-previous['summary']['fifo']['old128'],
   earlier=sum(i>1 for i in lags),distinct=len(ids),max_lag=max(lags))
  with zipfile.ZipFile(root/f'{seed}-{time.time_ns()}.zip','x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:snapshot(z,'cue128',b,c)
  write(p,dict(source=previous['sha'],metrics=vals,lags=lags,previous=was,trace=trace,checkpoint=Path(z.filename).name,sha=sha(Path(z.filename))))
  counts.update(lags);old_counts.update(was);results.append(vals)
 report={k:mean(v[k] for v in results) for k in results[0]}
 print(report,counts.most_common(4));write(root/'summary.json',dict(metrics=report,lag=counts,previous=old_counts))
if __name__=='__main__':main()

