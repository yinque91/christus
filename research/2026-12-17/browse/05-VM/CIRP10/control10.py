from pathlib import Path
import sys,time
R=Path(__file__).parent.resolve();(R/'controls').mkdir(exist_ok=True)
def archive(k):
 p=R/k
 if p.exists():p.rename(R/'controls'/(k+'-'+str(time.time_ns())))
def set_mode(mode):
 if mode=='START':
  import msvcrt
  with (R/'live/cirp10.lock').open('a+b') as f:
   msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
   archive('STOP');archive('PAUSE')
  from monitor10 import monitor
  monitor()
 elif mode in ('STOP','PAUSE'):(R/mode).touch()
 elif mode=='RESUME':archive('PAUSE')
 else:raise ValueError(mode)
if __name__=='__main__':set_mode(sys.argv[1])
