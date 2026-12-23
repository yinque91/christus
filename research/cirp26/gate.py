"""Read-only stage admission. No deployment or experiment launch."""
from register import *
def gate():
 verify()
 parents=read(R/'parent.json')
 assert all(sha(P/k)==h for k,h in parents['hashes'].items())
 cfg=read(R/'protocol.json');s=read(R/'results.json');audit=read(R/'deep_checked.json')
 assert not audit['errors'] and audit['pairs']==54 and len(cfg['seeds'])==32
 assert len(read(R/'per_seed.json'))==32
 for n in cfg['seeds']:
  f=read(R/'formal'/f'{n}.json')
  assert f['seal']==sha(R/'seal.json') and f['llm']==0 and sha(R/'formal'/f['file'])==f['sha256']
 cue=read(R/'cue/summary.json')['metrics'];a=(R/'acceptance.log').read_text('utf-8-sig')
 assert '32/32 checkpoint reload' in a and '64/64' in a
 return dict(parent=parents['step'],formal='32/32 sealed',recovery=True,strict_equal_cpu=False,primary=bool(s['superior']),
   beats_hold=s['means']['A']['known']<s['means']['A']['hold'],cue_improved_both=max(cue['old_delta'],cue['new_delta'])<0,
   live_upgrade='HOLD',MFSC='0/7',next='independent offline action-conditioned retrieval comparison only')
if __name__=='__main__':
 result=gate();print(result)
 if '--save' in sys.argv:write(R/'gate.json',result)
 if '--manifest' in sys.argv:
  exclude={'source_manifest.json','source_manifest.sha256','PAUSE','STOP','study.lock'}
  entries={f.relative_to(R).as_posix():sha(f) for f in sorted(R.rglob('*')) if f.is_file() and f.name not in exclude and '__pycache__' not in f.parts and not f.name.endswith(('-shm','-wal','.lock'))}
  write(R/'source_manifest.json',dict(date=time.time(),algorithm='SHA256',entries=entries))
  with (R/'source_manifest.sha256').open('x') as f:f.write(sha(R/'source_manifest.json')+'  source_manifest.json\n')
  print(len(entries))
 if '--check' in sys.argv:
  assert sha(R/'source_manifest.json')==(R/'source_manifest.sha256').read_text().split()[0]
  for k,h in read(R/'source_manifest.json')['entries'].items():
   if sha(R/k)!=h:raise ValueError(k)
  print('Manifest verified')

