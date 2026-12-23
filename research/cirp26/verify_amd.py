from register4 import *
def integrity():
 verify4();parent=read4(ROOT4/'inheritance4.json')
 assert parent['version']==sha4(P3/'manifest3.json')
 assert parent['ledger']==sha4(ROOT4/'live/long02.db')
 for file,h in read4(ROOT4/'parent.json')['hashes'].items():assert sha4(P3.parent/'CIRP11'/file)==h
 for seed,src in parent['sources'].items():
  for folder,(name,h) in src.items():assert sha4(P3/folder/name)==h
  name,h=read4(ROOT4/'heritage3.json')['seeds'][seed];assert sha4(P3.parent/'CKF01/paired2'/name)==h
  for folder in ('formal4','channels4'):
   f=DST/folder;row=read4(f/f'{seed}.json')
   assert not row['llm'] and sha4(f/row['file'])==row['sha']
   if folder=='formal4':assert row['seal']==sha4(ROOT4/'seal4.json')
 assert sha4(ROOT4/'channels4.py')==read4(DST/'channels4/plan.json')['sha']
 x=read4(DST/'results4.json');q=read4(DST/'independent4.json')
 gap=max(abs(r[a]-x['losses'][a][i]) for i,r in enumerate(q['seedwise']) for a in r)
 print('Origins and 64 indexed archives verified; independent difference',gap,'posterior',q['max_posterior_difference'])
 assert gap<1e-8 and q['max_posterior_difference']<1.e-7
def inventory():
 table={}
 for root in [ROOT4,DST]:
  ignore={'manifest4.json','manifest4.sha256','STOP4','PAUSE4','STOP'}
  for f in sorted(root.rglob('*')):
   if f.is_file() and f.name not in ignore and not f.name.endswith(('.lock','-shm','-wal')) and '__pycache__' not in f.parts:table[str(f)]=sha4(f)
 return table
if __name__=='__main__':
 integrity()
 if '--seal' in sys.argv:
  write4(DST/'manifest4.json',dict(time=time.time(),sha256=inventory()))
  with (DST/'manifest4.sha256').open('x') as f:f.write(sha4(DST/'manifest4.json')+'  manifest4.json\n')
 if (DST/'manifest4.json').exists():
  assert sha4(DST/'manifest4.json')==(DST/'manifest4.sha256').read_text().split()[0]
  entries=read4(DST/'manifest4.json')['sha256']
  for name,h in entries.items():
   if sha4(Path(name))!=h:raise ValueError(name)
  print('Archive manifest verified',len(entries))

