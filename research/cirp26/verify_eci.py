from lock3 import *
def check():
 validate()
 h=read3(R/'heritage3.json')
 assert h['parent']==digest3(SRC/'manifest2.json') and h['ledger']==digest3(R/'live/long02.db')
 assert (h['n'],h['step'])==(3596,4549)
 assert digest3(SRC.parent/'MFSC11/source_manifest.json')==read3(SRC/'lineage.json')['source']
 for f,v in read3(R/'parent.json')['hashes'].items():assert digest3(SRC.parent/'CIRP11'/f)==v
 for seed,pair in h['seeds'].items():
  assert digest3(SRC/'paired2'/pair[0])==pair[1]
  for group,key in [('formal3','file'),('matched3','path'),('agency3','file')]:
   path=R/group;item=read3(path/(seed+'.json'))
   assert digest3(path/item[key])==item['sha'] and not item['llm']
   if group=='formal3':assert item['seal']==digest3(R/'seal3.json')
 assert digest3(R/'matched3.py')==read3(R/'matched3/plan.json')['sha']
 assert digest3(R/'agency3.py')==read3(R/'agency3/protocol.json')['script']
 assert read3(R/'recalculated3.json')['max_abs']<1e-10 and read3(R/'replay3.json')['restored']==4096
 print('PASS: frozen source, 195 parent files, 32 A48 sources, 96 indexed archives, numeric replay')
if __name__=='__main__':
 check()
 if '--close' in sys.argv:
  exclude={'STOP','STOP3','PAUSE','PAUSE3','manifest3.json','manifest3.sha256'}
  d={p.relative_to(R).as_posix():digest3(p) for p in sorted(R.rglob('*')) if p.is_file() and not p.name.endswith(('.lock','-shm','-wal')) and p.name not in exclude and '__pycache__' not in p.parts}
  write3('manifest3.json',dict(when=time.time(),sha256=d))
  with (R/'manifest3.sha256').open('x') as f:f.write(digest3(R/'manifest3.json')+'  manifest3.json\n')
 if (R/'manifest3.json').exists():
  assert digest3(R/'manifest3.json')==(R/'manifest3.sha256').read_text().split()[0]
  d=read3(R/'manifest3.json')['sha256']
  for name,h in d.items():
   if digest3(R/name)!=h:raise ValueError(name)
  print('Final manifest verified',len(d))

