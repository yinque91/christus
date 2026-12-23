from experiment import *
from verify11 import load as restore_snapshot
from freeze2 import xs,dump,verify
from regime import split,revised
from statistics import mean
def recover(z,state):
 b,c=restore_snapshot(z,'A/ck',48,*state);p=Probe(b,c,'A')
 for k,v in json.loads(z.read('A/ck48.bank.json')).items():setattr(p.bank,k,np.array(v) if k in ('cut','active','loss') else v)
 return p
def err(y,truth):return float(((y[1:]-y[0]-truth[1:])**2).sum(-1).mean())
def block(p,w,z,label):
 estimates=[];loc,_,_,_=split(p.bank)
 for j in range(8):
  pair=w.sample();o=p.observe(pair,True);h=o[4]
  adaptive=revised(p.bank,o[1],o[2],loc)
  estimates.append([h['pred'],adaptive['pred'],w.truth['effects'],pair])
 store(z,label,estimates)
 return np.sqrt(np.mean([[err(i,k),err(j,k)] for i,j,k,_ in estimates],axis=0)).tolist()
def fork(seed,state,folder):
 info=read(ROOT/f'paired2/{seed}.json')
 src=ROOT/'paired2'/info['file'];assert hashfile(src)==info['sha']
 path=folder/f'{seed}-{time.time_ns()}.zip';result={};onset=int(np.random.default_rng([seed,982]).integers(4,14))
 with zipfile.ZipFile(src) as base,zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for name in ('stable','reversed'):
   p=recover(base,state);bench=Bench(seed,0,820);steps=[]
   for t in range(40):
    if name=='reversed' and t==onset:bench.table=-bench.table
    pair=bench.sample();o=p.observe(pair);idx=o[-2]
    s=split(p.bank);shadow=revised(p.bank,o[1],o[2],s[0])
    key=f'{name}/{t}'
    store(z,key+'.pre',dict(split=s,features=o[1],v=o[2],pair=pair,decision=idx,actions=o[3],model=o[4]['pred'],scores=o[4]['score'],support=o[-1],shadow=shadow['pred'],wire=p.b.net.wire,params=p.b.params(),llm=len(blocked)))
    frame=bench.apply(idx);y,mistakes,_=p.accept(o,idx,frame,key)
    store(z,key+'.post',dict(frame=frame,y=y,errors=mistakes,actual=bench.truth,params=p.b.params(),loss=p.bank.loss))
    steps.append([s[0],idx,err(o[4]['pred'],bench.truth['effects']),err(shadow['pred'],bench.truth['effects'])])
   snap(z,name+'/end',p)
   test=Bench(seed,2,821)
   if name=='reversed':test.table=-test.table
   last=block(p,test,z,name+'/test')
   result[name]=dict(onset=onset,breakpoint=split(p.bank)[0],final=last,steps=steps)
  # Physical cue intervention changes only pixels; the hidden mediator stays fixed.
  p=recover(base,state);test=Bench(seed,1,874);decouple=[]
  for j in range(8):
   pair=test.sample();alt=pair.copy()
   for frame in alt:
    bright=frame>np.median(frame);frame[bright]=np.where(frame[bright]>180,frame[bright]-82,frame[bright]+82)
   u=p.observe(pair,True)[4]['pred'];v=p.observe(alt,True)[4]['pred']
   decouple.append([pair,alt,u,v,test.truth['effects']])
  store(z,'decouple',decouple)
  result['appearance']=np.sqrt(np.mean([[err(i,k),err(j,k)] for _,_,i,j,k in decouple],axis=0)).tolist()
 assert not blocked
 return dict(seed=seed,path=path.name,sha=hashfile(path),result=result)
def main():
 verify();base=ROOT/'shift';base.mkdir(exist_ok=True)
 guard=(base/'single.lock').open('a+b');msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 if not (base/'plan.json').exists():dump('shift/plan.json',dict(time=time.time(),parent=hashfile(ROOT/'seal2.json'),files={k:hashfile(ROOT/k) for k in ['regime.py','stress.py','verify11.py']},scope='post hoc identifiability and correction. A48 twins stable vs reversal at hidden draw 4..13. Same 40 opportunities, original actor decides, alternative causal timing readout only. Eight novel tests after change; pixel intervention on separate eight. Compare paired effect RMSE and false breaks.'))
 for name,h in read(base/'plan.json')['files'].items():assert hashfile(ROOT/name)==h
 rows=[];state=parents()
 for seed in read(ROOT/'design2.json')['seeds']:
  check()
  while (ROOT/'PAUSE2').exists():check();time.sleep(1)
  if (ROOT/'STOP2').exists():return
  f=base/f'{seed}.json'
  if not f.exists():write(f,fork(seed,state,base))
  row=read(f);assert hashfile(base/row['path'])==row['sha'];rows.append(row['result'])
 result={}
 for name in ('stable','reversed'):
  result[name]=dict(mean=np.mean([x[name]['final'] for x in rows],axis=0).tolist(),splits=sum(x[name]['breakpoint']>0 for x in rows),improved=sum(x[name]['final'][1]<x[name]['final'][0] for x in rows),within2=sum(abs(x[name]['breakpoint']-48-x[name]['onset'])<=2 for x in rows))
 result['appearance']=np.mean([x['appearance'] for x in rows],axis=0).tolist()
 print(result);write(base/'summary.json',result)
if __name__=='__main__':main()

