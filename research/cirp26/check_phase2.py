"""Validate sealed inputs and experiment archives without opening the running observer."""
from freeze2 import *
from collections import Counter
def audit():
 verify()
 parent=xs(R/'parent.json');assert parent['step']==4549
 assert hashfile(S/'source_manifest.json')==xs(R/'lineage.json')['source']
 assert all(hashfile(R.parent/'CIRP11'/k)==v for k,v in parent['hashes'].items())
 assert hashfile(R/'live/long02.db')==xs(R/'lineage.json')['ledger']
 files=xs(R/'design2.json')['seeds'];assert len(files)==len(set(files))==32
 for seed in files:
  for folder,key in [('paired2','file'),('shift','path'),('forward','name')]:
   q=R/folder;v=xs(q/f'{seed}.json')
   assert hashfile(q/v[key])==v['sha']
   if folder=='paired2':assert v['seal']==hashfile(R/'seal2.json') and not v['llm']
 assert hashfile(R/'credit2.py')==xs(R/'credit_plan.json')['script']
 for folder,tag in [('shift','files'),('forward','source')]:
  for name,h in xs(R/folder/'plan.json')[tag].items():assert hashfile(R/name)==h
 x=xs(R/'outcomes.json');i=xs(R/'independent.json');assert i['largest_error']<1e-10
 assert len(xs(R/'credit_results.json')['rows'])==32
 assert all(abs(x['means'][k]['rmse']-i['means'][k])<1e-10 for k in 'ABCDEFGHI')
 print('PASS: 195 source items, 4549/3596, protocol, 96 indexed archives, 1440 independently checked statistics')
 print(dict(numerical_transfer=x['eligible'],active_advantage=x['active'],MFSC='not validated',live_upgrade=False))
if __name__=='__main__':
 audit()
 import sys
 if '--seal' in sys.argv:
  entries={p.relative_to(R).as_posix():hashfile(p) for p in sorted(R.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ['STOP','STOP2','PAUSE','PAUSE2','manifest2.json','manifest2.sha256'] and not p.name.endswith(('.lock','-shm','-wal'))}
  dump('manifest2.json',dict(time=time.time(),SHA256=entries))
  with (R/'manifest2.sha256').open('x') as f:f.write(hashfile(R/'manifest2.json')+'  manifest2.json\n')
 if (R/'manifest2.json').exists():
  assert hashfile(R/'manifest2.json')==(R/'manifest2.sha256').read_text().split()[0]
  d=xs(R/'manifest2.json')['SHA256']
  for name,h in d.items():
   if hashfile(R/name)!=h:raise ValueError(name)
  print('Manifest OK',len(d))

