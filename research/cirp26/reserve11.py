"""Single bounded resource admission, no services, no automatic reboot changes."""
from pathlib import Path
import os,ctypes,time,msvcrt,shutil,datetime,json
root=Path(__file__).resolve().parent
def mem():
 a=(ctypes.c_uint64*8)();a[0]=64
 if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(a)):raise OSError('RAM')
 return a[2],a[4]
def wait_and_run():
 (root/'controls').mkdir(exist_ok=True)
 f=(root/'controls/wait11.lock').open('a+b')
 msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
 end=time.time()+7200
 consecutive=0
 def tell(mode):
  row=dict(at=datetime.datetime.now().isoformat(timespec='seconds'),pid=os.getpid(),mode=mode,available=available,commit_headroom=commit,deadline=datetime.datetime.fromtimestamp(end).isoformat(timespec='seconds'))
  print(json.dumps(row),flush=True)
  p=root/'admission.tmp';p.write_text(json.dumps(row),'utf8');p.replace(root/'admission.json')
 while True:
  available,commit=mem()
  if (root/'STOP').exists():tell('STOPPED');return
  if time.time()>=end:tell('TIMED_OUT');return
  safe=available>3*1024**3 and commit>3*1024**3 and shutil.disk_usage(root).free>6*1024**3
  if (root/'PAUSE').exists():consecutive=0;tell('PAUSED')
  elif not safe:consecutive=0;tell('WAITING_FOR_MEMORY')
  else:
   consecutive+=1;tell('AVAILABLE')
   if consecutive>=2:
    tell('LAUNCH_REQUESTED')
    from monitor11 import run
    run()
    return
  time.sleep(20)
if __name__=='__main__':wait_and_run()
