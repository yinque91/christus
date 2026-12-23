"""Read-only verification by default. No subject import."""
from init6 import root,sha,read,put
import sys,os
os.chdir(root)
if not __debug__:raise RuntimeError('assertions required')
manifest=root/'SHA256SUMS_VIII.txt'
def files():
 for f in sorted(root.rglob('*')):
  if f.is_file() and f!=manifest and '__pycache__' not in f.parts and not f.name.endswith(('.lock','-shm','-wal','.pyc')):yield f
def verify():
 o=read('ORIGIN_VIII.json');prior=root.parent/'CIRP14'
 seal=prior/'SHA256SUMS_VII.txt'
 assert sha(seal)==o['seal']
 entries=seal.read_text('utf8').splitlines();assert len(entries)==o['verified']==2008
 for line in entries:
  h,k=line.split('  ',1);assert sha(prior/k)==h,k
  if k.startswith(('raw6/','raw7/')):assert sha(root/k)==h,k
 print('parent',len(entries),flush=True)
 assert sha(root/'regression7.log')==o['priorRegression'] and sha(root/'live/long02.db')==o['ledger']
 p=root/'PROTOCOL_VIII.json';q=root/'erratum_protocol8.json';proto=read(p);cfg=read(q)
 for k,h in proto['code'].items():assert sha(root/k)==h,k
 assert sha(root/'erratum8.py')==cfg['code'] and cfg['protocol']==sha(p)==read('RESULTS_VIII.json')['protocol']
 for k,t,seq,stamp in [('A','pilot',range(150001,150004),None),('B','pilot',range(150001,150004),None),('A','study',proto['discovery'],sha(p)),('B','core',proto['discovery'],sha(p)),('C','core',proto['confirmation'],sha(p)),('C','study',proto['confirmation'],sha(p)),('C','corrected',cfg['new'],sha(q))]:
  d=root/('CIRP15-'+k)
  for n in seq:
   a=read(d/f'{t}-{n}.idx')
   assert a['seed']==n and a['stamp']==stamp and a['llm']==0 and sha(d/a['file'])==a['sha'],n
 assert len(list(root.glob('CIRP15-*/*.idx')))==166
 assert 'Ran 12 tests' in (root/'test8.log').read_text('utf-8-sig') and (root/'test8.log').read_text('utf-8-sig').strip().endswith('OK')
 for f in ['CIRP15-A/recompute.log','CIRP15-C/recompute.log','checkfix8.log']:
  assert float((root/f).read_text('utf-8-sig').split()[-1])<1e-12
 print('validated 166 archives, original regression, ledger, code, tests and recomputation logs',flush=True)
if __name__=='__main__':
 verify()
 if '--seal' in sys.argv:
  assert not manifest.exists()
  put('ADMISSION_VIII.json',dict(upgrade=False,MFSC=0,criteria=7,formalJointSuccess=False,validPositive=['E23correction'],adverse=['E23retention'],inconclusive=['E21','E24','E25','E26'],invalid=['E22','E21-E23 future and all derivatives thereof'],supplement='ERRATUM_VIII.json descriptive only',llm=0,productionChanged=False,protocol=sha(root/'PROTOCOL_VIII.json')))
  rows=[sha(f)+'  '+f.relative_to(root).as_posix() for f in files()]
  with manifest.open('x',encoding='utf8') as stream:stream.write('\n'.join(rows)+'\n')
 else:
  rows=manifest.read_text('utf8').splitlines()
  for line in rows:
   h,k=line.split('  ',1);assert sha(root/k)==h,k
  assert len(rows)==sum(1 for _ in files())
 print('files',len(rows),'manifest',sha(manifest))

