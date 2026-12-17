"""Bounded, isolated continuation. No LLM or web transport."""
from runtime10 import *
from christus_hybrid_local.long02 import ledger
from migrate10 import load as read_json
import datetime as dt
def disk():return shutil.disk_usage(ROOT).free
def ram():
 x=(ctypes.c_uint64*8)();x[0]=64
 if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x)):return 0
 return x[2]
def stamp():return dt.datetime.now().isoformat(timespec='seconds')
def previous(s,b):
 # Reinstate an earlier motor state from the durable history by continuous key.
 raw=ledger(s.unified);records=[]
 for row in raw:
  if row['kind']!='visual_interact':continue
  obs=row['before']
  if not all('core.'+str(i) in obs for i in range(8)):continue
  key=np.array([obs['core.'+str(i)] for i in range(8)])
  records.append((float(np.linalg.norm(key-b.core)),row))
 if not records:return None
 d,row=min(records,key=lambda r:r[0])
 activation=np.r_[[row['before']['core.'+str(i)] for i in range(8)],list(row['error'].values())[:4]]
 b.net.z[M]=(b.net.z[M]+activation/(1+d))/2
 return dict(id=row['id'],step=row['step'],distance=d,trace=activation.tolist())
def inbox():
 for p in sorted((ROOT/'runs').glob('monitor*/events.jsonl')):
  events=list(map(json.loads,p.read_bytes().splitlines()))
  if events and events[-1]['event']!='result':raise RuntimeError('Unpaired event. Preserve for recovery.')
def monitor(seconds=3600):
 guard=lock();inbox()
 for key,h in read_json(ROOT/'lock10.json').items():
  if sha(ROOT/key)!=h:raise ValueError('source mismatch '+key)
 run=ROOT/'runs'/('monitor'+time.strftime('%Y%m%d-%H%M%S'));run.mkdir()
 deadline=time.time()+seconds
 s=None;env=None;counter=0
 def status(mode,**kw):
  d=dict(at=stamp(),pid=os.getpid(),mode=mode,decisions=counter,run=run.name,
      step=s.unified.step if s else None,deadline=dt.datetime.fromtimestamp(deadline).isoformat(timespec='seconds'),
      disk=disk(),ram=ram(),cpu=time.process_time(),**kw)
  emit(run/'status.jsonl',**d);state_file(ROOT/'monitor.json',d)
  print(json.dumps(d,ensure_ascii=False),flush=True)
 try:
  if disk()<6*1024**3 or ram()<3*1024**3:status('RESOURCE_GUARD');return
  s=restore();b=resume(s);status('RESTORED')
  env=vm(run);env.act('web','sample',61993)
  ctl=Control(env,run,b,'monitor');loop=attach(s,ctl);next_tick=time.monotonic();last=None
  while time.time()<deadline:
   if (ROOT/'STOP').exists():status('STOPPED');return
   if disk()<6*1024**3 or ram()<1200*1024**2:status('RESOURCE_GUARD');return
   if (ROOT/'PAUSE').exists():
    if last!='PAUSED':status('PAUSED')
    last='PAUSED';time.sleep(1);continue
   if last=='PAUSED':status('RESUMED');last=None
   if time.monotonic()<next_tick:time.sleep(.8);continue
   b.core=np.array(bank(s.unified)['core'])
   trace=previous(s,b);emit(run/'context.jsonl',index=counter+1,recall=trace)
   r=loop.step();counter+=1
   d=ctl.records[-1][0];m=Cortex.restore(ROOT/d['state']);pic=pixels(ROOT/d['image'])
   choices=[]
   for chan in (None,R,M,K):
    probe=copy.deepcopy(m);probe.off=() if chan is None else (chan,);probe.prepare(pic)
    choices.append(probe.select(d['options'])[0])
   assert choices[0]==d['choice']
   status('OBSERVED',index=counter,choice=d['options'][d['choice']],id=r['id'],change=r['change'],mae=r['mae'],
          alternatives=choices,changed=any(z!=choices[0] for z in choices[1:]),source_step=trace and trace['step'])
   next_tick=time.monotonic()+60
  status('COMPLETE')
 except BaseException:
  status('ERROR',error=traceback.format_exc());raise
 finally:
  if env:env.close()
  if s:s.runtime.adapter.close()
  guard.close()
if __name__=='__main__':monitor()

