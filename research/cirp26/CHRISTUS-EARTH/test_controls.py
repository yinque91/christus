from pathlib import Path
import sys
import subprocess
import time
import json
from concurrent.futures import ThreadPoolExecutor
def cmd(*args):
 return subprocess.run([sys.executable,'-B','local.py',*args],check=True,capture_output=True,text=True,timeout=120).stdout
def inspect():
 return Path('sessions')/Path('sessions/current').read_text().strip()
def waitfile(p):
 for _ in range(120):
  if p.exists():return
  time.sleep(.1)
 raise TimeoutError(p)
if __name__=='__main__':
 with ThreadPoolExecutor(max_workers=1) as w:
  t=w.submit(cmd,'start','--steps','800','--delay','.075')
  waitfile(Path('sessions/current'));f=inspect();waitfile(f/'monitor.json')
  cmd('pause');time.sleep(.6);j=json.loads((f/'latest.json').read_bytes())['step']
  time.sleep(.8);assert j==json.loads((f/'latest.json').read_bytes())['step']
  cmd('resume');time.sleep(.6);cmd('stop');print(t.result())
  end=json.loads((f/'latest.json').read_bytes())['step'];assert j<end<800
  cmd('resume','--steps','8');cmd('export')
  assert json.loads((f/'latest.json').read_bytes())['step']==end+8
  Path('data/controls.json').write_text(json.dumps(dict(pause=j,stop=end,restored=end+8,export=True)))
