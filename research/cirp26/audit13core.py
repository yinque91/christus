from init6 import *
parent=root.parent/'CIRP19'
lines=(parent/'SHA256SUMS_XII.txt').read_text('utf8').splitlines()
for row in lines:
 h,k=row.split('  ',1);assert sha(root/k)==h,k
with sqlite3.connect(root/'live/subject/storage/wphr.db') as db:
 db.execute('update checkpoints set path=replace(path,?,?)',(str(parent),str(root)))
import experimentXII
from restXII import *
cfg=read('PROTOCOL_XII.json')
e=read('EPISODES_XII.json')['events'];t=read('TEMPO_XII.json')['rows']
p=origin();count=0
for n in cfg['parents']:
 a=load12('quiet',n);b=load12('wake',n)
 for i in range(3):
  q=reload9((DX/f'end-{n}-{i}.zip').read_bytes(),p)
  assert q.c.step_index==5061 and len(q.bank.ids)==496
  count+=1
print(q.c.specs,q.c.h.shape,q.c.c.shape,q.c.dt)
print(q.c.state_arrays().keys())
r=read('PAUSE_XII.json')['events'];z=[v for v in r if v['arm']=='learned']
summary=[len(set((v['n'],v['i']) for v in z if v['gap']>=k and (not same or v['same']))) for k,same in [(1,False),(3,False),(3,True)]]
summary+=[len(z),sum(v['history']>0 for v in z),sum(v['probes']>0 for v in z)]
assert summary==[33,30,24,51,42,12]
put('origin13.json',dict(parent=sha(parent/'SHA256SUMS_XII.txt'),files=len(lines),branches=count,step=5061,stats=summary,units=q.c.total_units,concept=q.c.concept_dim,modules=q.c.module_names,ledger=sha(root/'live/long02.db')))
print(summary)

