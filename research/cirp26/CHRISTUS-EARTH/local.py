"""CLI controls for bounded, independent local runs."""
from run8 import *
import argparse,csv
sessions=ROOT/'sessions'
def location():
 name=(sessions/'current').read_text().strip()
 assert name.isdigit()
 return sessions/name
def restore(folder):
 q=read(folder/'latest.json');path=folder/q['path']
 assert path.parent==folder and digest(path)==q['sha']
 return Habitat.restore(path)
def flag(folder,k):
 path=folder/k
 if path.exists():path.rename(folder/(k+'-'+str(time.time_ns())))
def export(folder):
 with (folder/f'export-{time.time_ns()}.csv').open('x',newline='') as f:
  w=csv.writer(f);w.writerow(['tick','seconds','body','x','y','vx','vy','energy','mass','temp','health','dx','dy','pressure','flow','signal1','signal2','bond','change'])
  for path in sorted(folder.glob('log-*.npz'),key=lambda p:int(p.stem[4:])):
   with np.load(path) as z:
    t,b,a,d=z['t'],z['body'],z['a'],z['plastic']
    for j,q in enumerate(t):
     for i in range(a.shape[1]):w.writerow([q,q*.1,i,*b[j,i],*a[j,i],d[j,i]])
def main():
 p=argparse.ArgumentParser()
 p.add_argument('action',choices=['start','resume','pause','stop','speed','export','status'])
 p.add_argument('--n',type=int,default=16);p.add_argument('--steps',type=int,default=512)
 p.add_argument('--delay',type=float,default=.04);p.add_argument('--seed',type=int,default=239000)
 p.add_argument('--mode',default='both',choices=['both','weight','structure','frozen','cut','noBody','noMemory','noAudio'])
 p.add_argument('--capacity',type=int,default=20);p.add_argument('--domain',type=int,choices=range(4),default=0)
 a=p.parse_args();assert 1<=a.n<=1024 and 1<=a.steps<=100000 and 0<=a.capacity<=128
 if a.action=='start':
  lk=lock();guard();sessions.mkdir(exist_ok=True)
  name=str(time.time_ns());folder=sessions/name;folder.mkdir();(sessions/'current').write_text(name)
  h=Habitat([i%96 for i in range(a.n)],a.seed,a.domain,a.mode,a.capacity)
  (folder/'delay').write_text(str(a.delay));dump(folder/'start.json',h.args)
 else:
  folder=location()
  if a.action in ('pause','stop'):(folder/a.action.upper()).touch();return
  if a.action=='status':print(read(folder/'monitor.json'));return
  if a.action=='speed':
   temp=folder/'speed.tmp';temp.write_text(str(a.delay));temp.replace(folder/'delay');return
  if a.action=='export':export(folder);return
  if (folder/'PAUSE').exists() and not (folder/'STOP').exists():
   flag(folder,'PAUSE');return
  lk=lock();h=restore(folder);flag(folder,'STOP');flag(folder,'PAUSE')
  if (folder/f'log-{h.w.tick}.npz').exists():
   new=sessions/str(time.time_ns());new.mkdir();dump(new/'from.json',read(folder/'latest.json'))
   folder=new;(sessions/'current').write_text(new.name)
 print('Earth',folder,h.w.tick,flush=True)
 execute(h,folder,h.w.tick+a.steps,True,chunk=min(32,max(4,2048//h.w.n)))
 print('Saved',h.w.tick)
if __name__=='__main__':main()
