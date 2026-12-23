from scoreXI import *
cfg=read('PROTOCOL_XI.json')
rows=[]
for n in cfg['parents']:
 d=get11(n);z=[]
 for b in d['branches']:
  a=b['arms'];l=a['full']['rows']
  assert all(r['a']==w['a'] and r['base']==w['base'] for r,w in zip(a['passive']['rows'],a['native']['rows']))
  for t,r in enumerate(l):
   y=np.array(r['yAll'])
   e=np.mean((np.array(r['p'])-y)**2,axis=1);old=np.mean((np.array(r['base'])-y)**2,axis=1)
   z.append(dict(step=t,k=r['k'],changed=r['tag'],native=int(r['native']),a=int(r['a']),raw=float((e-old).mean()),risk=float((risk(r['p'],y)-risk(r['base'],y)).mean()),margin=float(r['f'][0]-min(r['f'])),past=bool(t>0 and l[t-1]['tag']=='changed')))
 rows.extend(z)
summary={}
for tag in ['stable','changed','outlier']:
 for k in range(3):
  q=[a for a in rows if a['changed']==tag and a['k']==k]
  if q:summary[tag+str(k)]=dict(n=len(q),risk=np.mean([a['risk'] for a in q]),raw=np.mean([a['raw'] for a in q]),switched=sum(a['native']!=a['a'] for a in q))
print(summary)
put('COST_XI.json',dict(summary=summary,rows=rows,scope='Post hoc conditional association, same encounter and five held outcomes. No other trajectories inferred.'))

