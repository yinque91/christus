from inherit7 import *
import sys,platform,statistics
def inventory():
 for f in sorted(root.rglob('*')):
  if f.is_file() and f.name!='SHA256SUMS_VII.txt' and f.suffix!='.lock' and '__pycache__' not in f.parts and not f.name.endswith(('-shm','-wal')):yield f
def inspect():
 source=read('ORIGIN_VII.json');assert validate()==1618
 assert sha(prior/'SHA256SUMS_VI.txt')==source['seal']
 assert sha(root/'live/long02.db')==source['ledger']==sha(prior/'live/long02.db')
 for s in ['core_protocol7','PROTOCOL_VII','port_protocol7','boundary_protocol7','replicate_protocol7']:
  for f,v in read(s+'.json')['files'].items():assert sha(root/f)==v,f
 for f in (prior/'raw6').glob('*'):
  if f.is_file():assert sha(f)==sha(root/'raw6'/f.name)
 rows=[]
 for f in (root/'raw7').glob('*.idx'):
  q=read(f);assert not q['llm'] and q['sha']==sha(f.with_name(q['file']))
  rows.append(q)
 assert len(rows)==165
 assert len(read('STRUCTURE_TRANSFER_VII.json')['dossiers'])==40
 assert len(read('RESULTS_VII.json')['rows'])==32
 return dict(phase='CIRP14 Phase VII',subject=source['subject'],step=4549,entries=3596,priorManifest=source['seal'],priorFiles=1618,rawBytes=sum(t.stat().st_size for t in Path('raw7').glob('*')),indexed=len(rows),failures=[p.name for p in Path('raw7').glob('*.failure')],resourceMinBytes=[min(v['mem'][i] for v in rows) for i in [0,1]],recordedCPUSeconds=sum(a['cpu'] for a in rows),runtime=platform.python_version(),llm=0,gpu='hidden, CPU numeric execution, no global telemetry',approval=False,production_upgrade=False,mfsc='0/7',L3=0,tests='8/9 original. Full diagnostic payload not identical, 3840 paired behavioral records equal in separate audit.',limitations=['one inherited identity only','no independent-subject transplant','E15-19 are numerical branches, no production control','no strict MFSC or L3'])
if __name__=='__main__':
 r=inspect();f=root/'SHA256SUMS_VII.txt'
 if '--seal' in sys.argv:
  put('ADMISSION_VII.json',r)
  with f.open('x',encoding='utf8') as g:
   for p in inventory():g.write(sha(p)+'  '+p.relative_to(root).as_posix()+'\n')
 if '--pre' not in sys.argv:
  lines=f.read_text('utf8').splitlines()
  for row in lines:
   h,s=row.split('  ',1);assert sha(root/s)==h,s
  print('Verified',len(lines),'SHA256',sha(f))
 print(r)
