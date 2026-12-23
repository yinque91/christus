from events8 import *
lock=root/'erratum_protocol8.json'
def corrected(data):
 out={}
 for tag,d in data.items():
  out[tag]={}
  for k in d[0]['posterior']:
   losses=[]
   for r in d:
    p=np.array(r['posterior'][k])
    y=1-np.array(r['next'])
    err=(.2+.6*p-y)**2
    losses.append((err[:10] if tag=='evidence' and r['case']=='E' else err).mean())
   out[tag][k]=np.mean(losses)
 return out
def fresh(n):
 W,trace=fitmeta(n)
 d=events(n,23,'ABCDEFGH',90,1)
 p=evidence(W,np.hstack([r['e'] for r in d]),np.concatenate([r['v'] for r in d],axis=1),n)
 g=np.random.default_rng([n,80023])
 for i,r in enumerate(d):
  r['posterior']={k:v[:,i*12:(i+1)*12] for k,v in p.items()}
  r['target']=r['truth']^(g.random(r['truth'].shape)<.2)
  r['next']=1-r['target']
 return dict(params=W,training=trace,streams={'transfer':d},llm=len(blocked))
if __name__=='__main__':
 protocol=check8()
 stamp=sha(root/'erratum8.py')
 if 'freeze' in sys.argv:
  put(lock,dict(code=stamp,protocol=sha(root/'PROTOCOL_VIII.json'),new=list(range(153024,153056)),status='Post-discovery supplementary only. E22 invalid. No replacement or promotion.',method='Invert old next only for future metrics. Fresh fit unchanged, target noise <.2 new independent stream [seed,80023]. Equal case MSE. Initial minus learn paired mean t CI and two-sided exact sign, unadjusted descriptive. Keep all 32.'))
  sys.exit()
 cfg=read(lock);assert stamp==cfg['code'] and cfg['protocol']==sha(root/'PROTOCOL_VIII.json')
 guard=(root/'guard8.lock').open('a+b');msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
 result={}
 for group,k,t in [('new','C','corrected'),('discovery','A','study'),('confirmation','C','study')]:
  rows=[]
  for n in cfg.get(group,protocol.get(group)):
   guard8()
   if t=='corrected' and not (folder(k)/f'{t}-{n}.idx').exists():save(k,t,n,fresh(n),sha(lock))
   rows.append(corrected(load8(k,t,n)['streams']))
  a=[x['transfer'] for x in rows]
  result[group]=dict(rows=rows,summary=stat(rows),effect=compare([x['initial']-x['learn'] for x in a]))
  print(group,result[group]['effect'])
 put('ERRATUM_VIII.json',result)

