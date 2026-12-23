import sqlite3,collections,json,hashlib
from pathlib import Path
d=Path('audit15')
with sqlite3.connect('file:live/long02.db?mode=ro&immutable=1',uri=True) as db:
 assert db.execute('pragma quick_check').fetchall()==[('ok',)]
 data=db.execute('select seq,uid,kind,data from observed order by seq').fetchall()
ids=set();events=[];kinds=collections.Counter()
for seq,uid,k,raw in data:
 r=json.loads(raw);assert r['id']==uid and r['kind']==k and uid not in ids
 ids.add(uid);kinds[k]+=1
 if k=='REFLECT':events.append([seq,r['step'],r['status'],hashlib.sha256(uid.encode()).hexdigest()])
assert len(ids)==3596 and len(events)==21
out=dict(rows=len(ids),kinds=kinds,reflect=events,origin=collections.Counter(json.loads(x[-1])['origin'] for x in data))
with (d/'ledger.json').open('x') as f:json.dump(out,f)
files=[json.loads(x) for x in (d/'files.jsonl').read_text('utf8').splitlines()]
count=collections.defaultdict(collections.Counter)
for path,size,h,k in files:
 a=path.split('/');branch='/'.join(a[:(3 if a[1]=='VMDesktop' and len(a)>3 else 2)]) if len(a)>2 else a[0]
 count[branch][k]+=1
with (d/'coverage.md').open('x',encoding='utf8') as f:
 f.write('# 可见材料索引\n\n按路径计数，归档栏含数据与日志文件名，不代表已逐项解析。XIV 为副本内清单，outputs 为当前工作区历史分支。\n\n|位置|源码与页面|Markdown|其他列入索引的材料|\n|---|---:|---:|---:|\n')
 for k,v in sorted(count.items()):f.write(f"|{k}|{v['source']}|{v['report']}|{v['archive']}|\n")
print(len(ids),len(events))
