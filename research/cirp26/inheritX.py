from init6 import *
import gzip,zipfile,io
from collections import Counter
src=root.parent/'CIRP16'
a={}
for parent,phase in [('CIRP15','VIII'),('CIRP16','IX')]:
 base=root.parent/parent;manifest=base/f'SHA256SUMS_{phase}.txt'
 lines=manifest.read_text('utf8').splitlines()
 for row in lines:
  h,k=row.split('  ',1);assert sha(base/k)==h,k
  if k.endswith(('.py','.md')):(base/k).read_text('utf-8-sig',errors='replace')
 a[parent]=[len(lines),sha(manifest)]
with sqlite3.connect(root/'live/subject/storage/wphr.db') as db:
 db.execute('update checkpoints set path=replace(path,?,?)',(str(src),str(root)))
with sqlite3.connect((root/'live/long02.db').as_uri()+'?immutable=1',uri=True) as db:
 assert [json.loads(r[0])['id'] for r in db.execute('select data from observed order by seq')]==read('origin6.json')['history']
counts=Counter()
for n in read('protocol9.json')['seeds']:
 for k,h in read(root/f'ix/{n}.json')['files'].items():
  f=root/'ix'/k;assert sha(f)==h
  if k.endswith('.zip'):
   with zipfile.ZipFile(f) as z:
    assert z.testzip() is None
    b=json.loads(z.read('bank'));assert len(b['ids']) in (180,252)
   counts['snapshots']+=1
 with gzip.open(root/f'ix/{n}.gz') as f:d=json.load(f)
 counts['shamFlags']+=d['sham']
 for v in d['data']:
  counts['branches']+=1;counts['steps']+=len(v['log'])
  for x,y in zip(v['probes'][2],v['cuts']['reg'],strict=True):
   counts['swaps']+=1
   counts['nonTie']+=x['score'].count(max(x['score']))==1
   if x['a']!=y['a']:
    counts['change']+=1;assert x['score']==y['score'] and x['score'][x['a']]==x['score'][y['a']]
assert list(map(counts.get,['branches','steps','swaps','change','snapshots','shamFlags']))==[96,10368,1152,49,192,32]
put('inheritX.json',dict(check=a,stats=dict(counts),archive=sha(root/'raw6/pixels-132000.zip'),ledger=sha(root/'live/long02.db')))
print(counts)

