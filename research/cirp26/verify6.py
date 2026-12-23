"""Read-only integrity check by default. --seal is a one-shot closeout."""
import sys,zipfile,platform
from init6 import *
def files():
 for f in sorted(root.rglob('*')):
  if f.is_file() and f.name!='SHA256SUMS_VI.txt' and f.suffix!='.lock' and '__pycache__' not in f.parts and not f.name.endswith(('-shm','-wal')):yield f
def check():
 origin=read('origin6.json');assert verify5()==origin['verify']
 assert sha(root/'live/long02.db')==origin['ledger']
 for f in ['PROTOCOL_VI.json','centers_protocol6.json','challenge_protocol6.json','equal_protocol6.json','appearance_protocol6.json']:
  d=read(f)
  for key,h in {**d['code'],**d['inherited']}.items():assert sha(root/key)==h,key
 raw=root/'raw6';idx=list(raw.glob('*.idx'));assert len(idx)==164
 for f in idx:
  r=read(f);assert not r['llm'] and sha(raw/r['file'])==r['sha']
 for k in ['parent-*.zip','pixels-*.zip','appearance-*.npz']:
  rows=list(raw.glob(k));assert len(rows)==32
  for f in rows:
   with zipfile.ZipFile(f) as z:assert z.testzip() is None
 return dict(parent=origin['verify'],subject=origin['subject'],step=origin['step'],entries=len(origin['history']),rawBytes=sum(f.stat().st_size for f in raw.iterdir()),indices=len(idx),llm=0,python=platform.python_version(),gpu='disabled in research process; host utilization not measured',cpu='idle class; single BLAS thread',minAvailable=min(read(f)['mem'][0] for f in idx),minCommit=min(read(f)['mem'][1] for f in idx),production_upgrade=False,MFSC='0/7',admitted=False,scope='offline controlled experiments only')
if __name__=='__main__':
 admission=check();manifest=root/'SHA256SUMS_VI.txt'
 if '--seal' in sys.argv:
  put('ADMISSION_VI.json',admission)
  with manifest.open('x',encoding='utf8') as f:
   for p in files():f.write(sha(p)+'  '+p.relative_to(root).as_posix()+'\n')
 if '--pre' not in sys.argv:
  entries=manifest.read_text('utf8').splitlines()
  for row in entries:
   h,path=row.split('  ',1);assert sha(root/path)==h,path
  print('Verified',len(entries),'files. SHA256',sha(manifest))
 print(admission)
