from branches15 import *
import collections
p=Path(read('audit15/inventory.json')['origin'])/'VMDesktop/CIRP13'
reg=read(p/'PROTOCOL_VI.json');ref=read(p/'STRUCTURE_FORMATION_VI.json')
rows=[];sources={}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for n,stored in zip(reg['seeds'],ref['nodes']):
 paths=[p/f'raw6/{k}-{n}.gz' for k in ('main','challenge')]
 for h in paths:sources[h.name]=digest(h)
 d,ch=map(gz,paths);t=d['transfer'];g=d['training']['graph'];nodes=g['nodes'];assert len(nodes)==len(stored)
 losses=[];delete=[]
 for cell in ch['scenes'].values():
  y=np.array(cell['y'])
  err=lambda x:float(np.mean((y-np.array(x))**2))
  losses.append({k:err(z) for k,z in cell['pred'].items()})
  delete.append([err(z)-losses[-1]['full'] for z in cell['deletes']])
 avg={k:sum(l[k] for l in losses)/len(losses) for k in losses[0]}
 for j,(node,v) in enumerate(zip(nodes,stored)):
  assert node==v['node'] and node==g['trace'][j]['node']
  wins={k for k,b in t.items() if k!='interference' and b['removeOne'][j]>b['curves']['full'][0]+1e-8}
  screen='fresh' in wins and len(wins&set('transfer noise composition delay reversal'.split()))>=2
  flips=0;change=[]
  for r in ch['records']:
   a,b=r['logs'][0],r['logs'][j+1];truth=int(r['kind']=='A')
   flips+=sum(x['a']!=y['a'] for x,y in zip(a,b));change.append((b[-1]['p']-truth)**2-(a[-1]['p']-truth)**2)
  ok=screen and flips>0 and min(z[j] for z in delete)>0 and all(avg['full']<avg[k] for k in ['parameter','random','generic'])
  assert ok==v['passes'] and abs(np.mean(change)-v['BrierGain'])<1e-12
  rows.append(dict(n=n,j=j,node=node,nested=max(node[:2])>=g['width'],screen=screen,ok=ok,flips=flips,gain=np.mean(change),product=ok and avg['full']<avg['product']))
ok=[r for r in rows if r['ok']]
totals=dict(seeds=len(reg['seeds']),nodes=len(rows),passes=len(ok),nested=sum(r['nested'] for r in rows),nestedPass=sum(r['nested'] for r in ok),groups=len({r['n'] for r in ok}),types=collections.Counter(str(r['node'][:2]) for r in ok),positive=sum(r['gain']>0 for r in ok),negative=sum(r['gain']<0 for r in ok))
print(totals)
with open('audit15/graph_verified.json','x') as f:json.dump(dict(rows=rows,summary=totals,inputs=sources),f,default=lambda x:x.tolist())


