from habitat import *
import msvcrt
from concurrent.futures import ThreadPoolExecutor
def lock():
 h=(DATA/'earth.lock').open('a+b');msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1);return h
def stamp(path,d):
 p=path.with_suffix('.tmp');p.write_text(json.dumps(d),encoding='utf8');p.replace(path)
def freeze(tag):
 dump(DATA/f'{tag}.json',dict(time=time.time(),hashes={x.name:digest(x) for x in [*ROOT.glob('*.py'),ROOT/'PROTOCOL.md']},genesis=digest(DATA/'genesis.npz')))
def execute(h,folder,end,control=False,chunk=32):
 folder=Path(folder);folder.mkdir(exist_ok=True)
 last=h.w.tick;start=time.perf_counter();pending=None
 def snapshot():
  name=folder/f'state-{h.w.tick}.npz'
  if not name.exists():h.save(name)
  stamp(folder/'latest.json',dict(step=h.w.tick,path=name.name,sha=digest(name)))
 snapshot()
 with ThreadPoolExecutor(max_workers=1) as writer:
  while h.w.tick<end:
   guard()
   if control and (folder/'PAUSE').exists():
    snapshot()
    while (folder/'PAUSE').exists() and not (folder/'STOP').exists():time.sleep(.3)
   if control and (folder/'STOP').exists():break
   if sum(z.stat().st_size for z in folder.iterdir())>2*1024**3:raise RuntimeError('2 GiB quota')
   frames=[];t=h.w.tick
   for _ in range(min(chunk,end-t)):
    frames.append(h.step())
    if control:
     if (folder/'STOP').exists() or (folder/'PAUSE').exists():break
     if (folder/'delay').exists():time.sleep(np.clip(float((folder/'delay').read_text()),0.,2.))
   if pending:pending.result()
   pending=writer.submit(store,folder/f'log-{t}.npz',frames)
   w=h.w
   stamp(folder/'monitor.json',dict(tick=w.tick,seconds=w.tick*.1,wall=time.perf_counter()-start,n=w.n,ramMiB=usage(),ledger=w.residual().tolist(),energy=float(w.e[:w.n].mean()),contacts=len(w.contacts),edits=int(h.d.edits.sum()),positions=w.x.tolist(),signals=w.sound.tolist()))
   if w.tick-last>=224 or control:
    pending.result();snapshot();last=w.tick
    if not control:print(w.tick,usage(),flush=True)
  if pending:pending.result()
 snapshot()
 return h
if __name__=='__main__':
 lk=lock();assert read(DATA/'stage7.json')['ok']
 freeze('protocol8')
 ids=list(range(96))+list(range(0,96,3))
 h=Habitat(ids,231600);t=time.time();execute(h,DATA/'colony',1120)
 assert h.w.tick==1120 and np.max(abs(h.w.residual()))<1e-7
 dump(DATA/'stage8.json',dict(steps=1120,elapsed=time.time()-t,edits=h.d.edits,ledger=h.w.residual(),ram=usage()))
