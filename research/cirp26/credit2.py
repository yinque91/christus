"""Local single-feedback counterfactuals. Alter only the evidence of one observation."""
from experiment import *
from freeze2 import xs,dump,verify
from statistics import mean
from collections import Counter
def evidence(seed,cfg,base):
 p=ROOT/'paired2';info=xs(p/f'{seed}.json');archive=p/info['file']
 assert sha(archive)==info['sha']
 cases=[];single=[];counts=Counter()
 with zipfile.ZipFile(archive) as z:
  def load(i,tag):return json.loads(z.read(f'A/{i}.{tag}.json'))
  for t in range(11,48):
   h=load(t,'pre');a=load(t-1,'post');prev=load(t-2,'post')
   if prev['loss'] is None:continue
   model=h['hypotheses'];scores=np.array(model['score']);ok=np.array(model['gate'])
   w=np.array(prev['loss'])
   def choice(loss):
    p=np.exp(-np.minimum(700,(loss-loss[:,ok].min())/2));p[:,~ok]=0;p/=p.sum()
    m=np.array(model['mean']);y=np.einsum('bd,bdac->ac',p,m)
    spread=(((m-y)**2).sum(-1)*p[:,:,None]).sum((0,1))
    old_novelty=(np.array(model['weight']).sum(0)[:,None]/(1+np.array(model['counts']))).sum(0)
    norm=np.median((scores-np.array(model['spread']))/old_novelty)
    score=spread+norm*(p.sum(0)[:,None]/(1+np.array(model['counts']))).sum(0)
    return int(np.lexsort((h['support'],score))[-1]),p,score
   full,after,estimated=choice(np.array(a['loss']));alternative,before,_=choice(w)
   assert np.max(abs(estimated-scores))<1e-9
   if full!=h['chosen']:counts['numerical_ties']+=1;continue
   bad=bool(a['counterexample']);counts['conflicts' if bad else 'ordinary']+=1
   if full!=alternative:counts['flip_bad' if bad else 'flip_good']+=1
   cases.append([t,bad,full,alternative,float(abs(before-after).sum())])
  # One active branch reconstructed from saved checkpoint, no resampling.
  from verify11 import load as restore_snapshot
  b,c=restore_snapshot(z,'A/ck',12,*base)
  # Reattach only stored numeric fields. No new model labels.
  q=Probe(b,c,'A')
  bank=json.loads(z.read('A/ck12.bank.json'))
  for k,v in bank.items():setattr(q.bank,k,np.array(v) if k in ('loss','cut','active') else v)
  h=load(12,'pre');o=q.observe(np.array(h['pair'],dtype='uint8'))
  assert o[-2]==h['chosen'] and np.array_equal(o[0].net.wire,h['wire'])
  assert np.max(abs(o[4]['score']-h['hypotheses']['score']))<1e-12
  actual=load(12,'post');q.accept(o,o[-2],np.array(actual['frame'],dtype='uint8'),'A/12')
  assert q.b.params()==actual['params'] and np.array_equal(q.c.h,actual['core'])
  # Remove the last evidence term, keep all transitions, measure on an independent
  # probe battery without modifying either subsequent experience or the policy.
  for t in (12,48):
   b,c=restore_snapshot(z,'A/ck',t,*base);q=Probe(b,c,'A')
   bank=json.loads(z.read(f'A/ck{t}.bank.json'))
   for k,v in bank.items():setattr(q.bank,k,np.array(v) if k in ('loss','cut','active') else v)
   errors=[]
   for domain in (1,2,3):
    for probe in json.loads(z.read(f'probes/{domain}.json')):
     pair=np.array(probe['frames'],dtype='uint8')
     o=q.observe(pair,True);target=np.array(probe['truth']['effects'])[1:];row=[]
     for intervention in ('reference','last_removed','only_pixels','no_core','no_R','no_image'):
      w=o[4]['weight'].copy()
      if intervention=='last_removed':
       stored=q.bank.loss;q.bank.loss=np.array(load(t-2,'post')['loss'])
       w=q.bank.infer(o[1],o[2])['weight'];q.bank.loss=stored
      if intervention=='only_pixels':w[:,11:]=0
      if intervention=='no_core':w[:,11:19]=0
      if intervention=='no_R':w[:,31:43]=0
      if intervention=='no_image':w[:,1:11]=0
      w/=w.sum()
      y=np.einsum('bd,bdac->ac',w,o[4]['mean'])
      row.append(float(np.mean(np.sum((y[1:]-y[0]-target)**2,axis=1))))
     errors.append(row)
   single.append(dict(t=t,terminal_conflict=load(t-1,'post')['counterexample'],rmse=np.sqrt(np.mean(errors,axis=0)).tolist()))
 return dict(seed=seed,counts=counts,trace=cases,probes=single)
def main():
 from freeze2 import hashfile
 verify();cfg=xs(ROOT/'design2.json');base=parents()
 assert hashfile(Path(__file__))==xs(ROOT/'credit_plan.json')['script']
 rows=[]
 for seed in cfg['seeds']:
  check()
  while (ROOT/'PAUSE2').exists():check();time.sleep(1)
  if (ROOT/'STOP2').exists():return
  rows.append(evidence(seed,cfg,base))
 report=dict(sums=sum((v['counts'] for v in rows),Counter()),means=np.mean([[i['rmse'] for i in v['probes']] for v in rows],axis=0).tolist())
 print(report);dump('credit_results.json',dict(summary=report,rows=rows))
if __name__=='__main__':main()

