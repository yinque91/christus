"""Read-only reproduction of sealed groups. Does not share the writer's lock or mutate any trial."""
from formal14 import *
def reproduce():
 assert __debug__
 lk=open('replay14.lock','a+b');msvcrt.locking(lk.fileno(),msvcrt.LK_NBLCK,1)
 cfg=cfg14();stats=[];deadline=time.monotonic()+900
 for n,s in zip(cfg['parents'],cfg['seeds']):
  guard14()
  while not (base14/f'{n}.json').exists():
   if time.monotonic()>deadline or list(base14.glob('*.failure')):raise RuntimeError('missing sealed trial')
   time.sleep(1);guard14()
  verifyIndex(n)
  pack(n,s,cfg['N'],cfg['arms'],base14,True)
  stats.append([n,sha(base14/f'{n}.json')])
 assert not blocked
 put('REPLAY_XIV.json',dict(arms=len(stats)*3*len(cfg['arms']),groups=stats,llm=len(blocked)))
if __name__=='__main__':reproduce()
