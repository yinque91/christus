from runner14 import *
def lock14():
 assert __debug__
 h=open('study14.lock','a+b');msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1)
 return h
def guard14():
 check()
 while Path('PAUSE14').exists():time.sleep(1);check()
 if sum(f.stat().st_size for f in base14.glob('*'))>1500*1024**2:raise RuntimeError('quota')
def cfg14():
 d=read('PROTOCOL_XIV.json')
 for f,h in d['files'].items():assert sha(Path(f))==h,f
 return d
def verifyIndex(n):
 a=read(base14/f'{n}.json')
 assert a['protocol']==sha(Path('PROTOCOL_XIV.json')) and not a['llm']
 for f,h in a['files'].items():assert sha(base14/f)==h
def run():
 lock=lock14()
 if 'freeze' in sys.argv:
  files=[p for p in root.glob('*.py')]+list((root/'runtime-source').rglob('*.py'))+[root/k for k in ('SHA256SUMS_XIII.txt','PRE_REGISTRATION_XIV.md','AUDIT_XIV.json','coreconfig13.json')]
  put('PROTOCOL_XIV.json',dict(time=time.time(),N=60,windows=[12,30,60],parents=list(range(161000,161032)),seeds=list(range(211400,211432)),arms=arms14,files={p.relative_to(root).as_posix():sha(p) for p in files}))
 d=cfg14();base14.mkdir(exist_ok=True)
 replay='verify' in sys.argv
 for n,s in zip(d['parents'],d['seeds']):
  guard14();idx=base14/f'{n}.json'
  if idx.exists():
   verifyIndex(n)
   if not replay:continue
  else:assert not replay
  t=time.time()
  try:pack(n,s,d['N'],d['arms'],base14,replay)
  except Exception:
   (base14/f'{n}.{time.time_ns()}.failure').write_text(traceback.format_exc());raise
  if not replay:put(idx,dict(protocol=sha(Path('PROTOCOL_XIV.json')),start=t,end=time.time(),llm=len(blocked),mem=resource_mem(),files={p.name:sha(p) for p in base14.glob(f'{n}-*')}))
 put('RECOVERY_XIV.json' if replay else 'SEALED_XIV.json',dict(groups=32,arms=96*len(d['arms']),time=time.time(),llm=len(blocked),hashes={str(n):sha(base14/f'{n}.json') for n in d['parents']}))
if __name__=='__main__':run()
