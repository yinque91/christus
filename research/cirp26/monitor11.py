"""Independent awake-time follow-up. Clock and hardware guards do not contribute actions."""
from monitor10 import *
from effects11 import Variant,inherited
def awake():
 n=ctypes.c_ulonglong()
 if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(n)):
  raise OSError('missing awake clock')
 return n.value/1.e7

def verified():
 for key,digest in read_json(ROOT/'lock11.json').items():
  if sha(ROOT/key)!=digest:raise ValueError(key)
 x=read_json(ROOT/'data/effects11.json')
 return x['E11'] and x['E12']
def run():
 guard=lock();inbox();ok=verified()
 session=None;guest=None;count=0;elapsed=0.
 dest=ROOT/'runs'/('monitor11-'+time.strftime('%Y%m%d-%H%M%S'));dest.mkdir()
 def status(mode,**attrs):
  state=dict(mode=mode,at=stamp(),pid=os.getpid(),decisions=count,run=dest.name,
             step=session.unified.step if session else None,active_seconds=round(elapsed,2),
             remaining_seconds=round(max(0.,3600-elapsed),2),method='contrast' if ok else 'legacy',
             disk=disk(),ram=ram(),cpu=time.process_time(),**attrs)
  emit(dest/'status.jsonl',**state);state_file(ROOT/'monitor.json',state)
  print(json.dumps(state,ensure_ascii=False),flush=True)
 try:
  if disk()<6*1024**3 or ram()<3*1024**3:status('RESOURCE_GUARD');return
  session=restore();b=resume(session)
  if ok:
   if session.unified.step==4505 and not hasattr(b,'models'):b=inherited()
   else:
    path=session.unified.self_state['self_model']['cirp10']['path']
    b=Variant.restore(ROOT/path)
  status('RESTORED')
  guest=vm(dest);guest.act('web','sample',18201)
  ctl=Control(guest,dest,b,'monitor');loop=attach(session,ctl)
  t=awake();wall=time.time();tick=0;paused=False;heartbeat=t
  while True:
   now=awake();utc=time.time()
   gap=utc-wall-(now-t)
   if not paused:elapsed+=max(0.,now-t)
   t=now;wall=utc
   if gap>5:status('SUSPEND_GAP',gap=round(gap,3))
   if elapsed>=3600:status('COMPLETE');break
   if (ROOT/'STOP').exists():status('STOPPED');return
   if disk()<6*1024**3 or ram()<1200*1024**2:status('RESOURCE_GUARD');return
   if (ROOT/'PAUSE').exists():
    if not paused or t-heartbeat>30:status('PAUSED');heartbeat=t
    paused=True;time.sleep(1);continue
   if paused:status('RESUMED');paused=False
   if elapsed<tick:
    if t-heartbeat>=30:status('MONITORING');heartbeat=t
    time.sleep(.8);continue
   b.core=np.array(bank(session.unified)['core'])
   trace=previous(session,b);emit(dest/'context.jsonl',index=count+1,recall=trace)
   result=loop.step();count+=1;d=ctl.records[-1][0];pic=pixels(d['image'])
   choices=[]
   for chan in (None,R,M,K):
    m=(Variant if ok else Cortex).restore(d['state'])
    m.off=() if chan is None else (chan,);m.prepare(pic)
    choices.append(m.select(d['options'])[0])
   assert choices[0]==d['choice']
   status('OBSERVED',index=count,id=result['id'],choice=d['options'][d['choice']],change=result['change'],
       mae=result['mae'],alternatives=choices,changed=len(set(choices))>1,
       source_step=trace and trace['step'])
   heartbeat=awake();tick=elapsed+60+heartbeat-t
 except BaseException:
  status('ERROR',error=traceback.format_exc());raise
 finally:
  if guest:guest.close()
  if session:session.runtime.adapter.close()
  guard.close()
if __name__=='__main__':run()
