"""Exploratory feedback test on fresh episodes. The actor sees only pixels, own command and observed result."""
from stress import *
from formation import extract
from world2 import draw
from collections import Counter

class Fresh(Bench):
 def sample(self):
  pair=super().sample()
  # Shared unobserved external wind; exogenous and independent of command.
  # Re-sample scenario before seeing predictions, with larger external variation.
  kick=np.array([3.,-2.])
  self.truth['free']+=kick;self.outcome+=kick
  return pair

def adapted(p,o,change):
 b,x,v,opts,h,i,support=o
 loc,off,col,improve=split(p.bank)
 shadow=revised(p.bank,x,v,loc)
 ix=int(np.lexsort((support,shadow['score']))[-1])
 out=(b,x,v,opts,shadow,ix,support) if change else o
 return out,(loc,off,col,improve),[int(i),ix]
def runbranch(seed,state,folder,testplan):
 info=read(ROOT/f'paired2/{seed}.json');src=ROOT/'paired2'/info['file']
 assert hashfile(src)==info['sha']
 path=folder/f'{seed}-{time.time_ns()}.zip';onset=int(np.random.default_rng([seed,953]).integers(5,14))
 res={}
 with zipfile.ZipFile(src) as parent,zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for name in ('original','adaptive'):
   p=recover(parent,state);w=Fresh(seed,0,9901);decision=[];breaks=[];prior=[]
   for j in range(48):
    if j==onset:w.table=-w.table
    pair=w.sample();obs=p.observe(pair)
    actual,s,alt=adapted(p,obs,name=='adaptive');ix=actual[-2];breaks.append(s[0])
    decision.append(ix);key=f'{name}/{j}'
    store(z,key+'.pre',dict(pair=pair,cue=obs[1],candidate=obs[3],motion=obs[2],index=ix,equal_history_choices=alt,
      predicted=actual[4]['pred'],cumulative=obs[4]['pred'],scores=actual[4]['score'],support=obs[-1],split=s,
      params=p.b.params(),wire=p.b.net.wire,llm=len(blocked)))
    frame=w.apply(ix);y,errors,_=p.accept(actual,ix,frame,key)
    # Raw execution residual available after feedback. Learns a local bias from
    # observed executions, no intervention pairs or hidden force parameters.
    correction=y-actual[4]['pred'][ix]
    prior.append(correction)
    store(z,key+'.post',dict(outcome=frame,observed=y,actual=w.truth,errors=errors,residual=correction,bank=p.bank.loss,params=p.b.params()))
    if j==23:snap(z,name+'/mid',p)
   snap(z,name+'/end',p)
   # Separate readout test. Last segment only. Robust real-observation residual.
   test=Fresh(seed,0,9902);test.table=-test.table
   begin=max(0,split(p.bank)[0]-48) if name=='adaptive' else 0
   bias=np.median(prior[begin:],axis=0) if prior[begin:] else np.zeros(2)
   samples=[]
   for j in range(28):
    pair=test.sample();o=p.observe(pair,True)
    actual,s,alt=adapted(p,o,name=='adaptive')
    forecast=actual[4]['pred']
    samples.append(dict(pair=pair,forecast=forecast,corrected=forecast+bias,truth=test.truth))
   store(z,name+'/tests',samples)
   res[name]=dict(actions=decision,onset=onset,breaks=breaks,bias=bias.tolist(),start=begin)
 assert not blocked
 return dict(name=path.name,sha=hashfile(path),res=res)
def evaluate(folder,raw):
 sums={};diffs=[];pre=[];treatment=[]
 for item in raw:
  a=item['res']['adaptive'];old=item['res']['original']
  diffs.append(sum(i!=j for i,j in zip(a['actions'],old['actions'])))
  pre.append(sum(i!=j for i,j in zip(a['actions'][:a['onset']],old['actions'][:a['onset']])))
 with_records=[]
 for name in ('original','adaptive'):
  for ver in ('forecast','corrected'):
   cm=Counter();rmse=[];free=[]
   for item in raw:
    with zipfile.ZipFile(folder/item['name']) as z:
     tests=json.loads(z.read(name+'/tests'))
     if ver=='forecast' and name=='adaptive':
      flip=[]
      for i in range(48):
       h=json.loads(z.read(f'{name}/{i}.pre.json'));alt=h['equal_history_choices']
       if alt[0]!=alt[1]:flip.append(i)
      treatment.append(flip)
    errors=[]
    for case in tests:
     p=np.array(case[ver]);t=case['truth'];free.append(float(np.linalg.norm(p[0]-t['free'])))
     errors.append(err(p,np.array(t['effects'])))
     for j in range(1,5):
      truth=np.linalg.norm(t['effects'][j])>np.linalg.norm(t['free'])
      decision=np.linalg.norm(p[j]-p[0])>np.linalg.norm(p[0])
      cm[('T' if truth==decision else 'F')+('P' if decision else 'N')]+=1
    rmse.append(mean(errors)**.5)
   sums[name+'_'+ver]=dict(net=mean(rmse),free=mean(free),confusion=cm,
    balanced=.5*(cm['TP']/(cm['TP']+cm['FN'])+cm['TN']/(cm['TN']+cm['FP'])))
 summary=dict(tests=sums,changed=sum(diffs),before=sum(pre),same_state_flips=sum(map(len,treatment)),seeds_changed=sum(bool(x) for x in diffs),case_flips=treatment)
 print(sums,sum(diffs),sum(pre),sum(map(len,treatment)))
 write(folder/'summary.json',summary)
def main():
 verify();folder=ROOT/'forward';folder.mkdir(exist_ok=True)
 f=(folder/'single.lock').open('a+b');msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 plan=folder/'plan.json'
 if not plan.exists():write(plan,dict(time=time.time(),parent=hashfile(ROOT/'seal2.json'),source={f:hashfile(ROOT/f) for f in ['forward2.py','regime.py','stress.py']},scope='exploratory only. Fresh exogenous displacement contexts, table sign change. Original vs actual temporal readout controlling actions. 48 episodes. At fixed final 28 novel probes compare raw and local median execution-error calibration for source discrimination, balanced accuracy. No online adjustment using labels.'))
 for k,h in read(plan)['source'].items():assert hashfile(ROOT/k)==h
 state=parents();raw=[]
 for seed in read(ROOT/'design2.json')['seeds']:
  check()
  while (ROOT/'PAUSE2').exists():check();time.sleep(1)
  if (ROOT/'STOP2').exists():return
  done=folder/f'{seed}.json'
  if not done.exists():write(done,runbranch(seed,state,folder,read(plan)))
  r=read(done);assert hashfile(folder/r['name'])==r['sha'];raw.append(r)
 evaluate(folder,raw)
if __name__=='__main__':main()

