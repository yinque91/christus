from study import *
from init6 import read
from channels5 import source4
q=read('audit6.json')
p=np.array(q['e01']);y=np.arange(512)%4==0
print('e01',((p>=.5)==y).mean(),((p-y)**2).mean(),(p[y]>=.5).mean(),(p[~y]<.5).mean())
print('mean raw',np.mean([a['raw'] for a in q['twins'] if a['support_overlap']]))
sc,sp,su,cnt=[np.array([a[i] for a in q['probes']]) for i in [4,5,6,7]]
print('all candidates',*[np.mean(m,axis=0) for m in (cnt,sc,sp,sc-sp,su)])
print('wins',*[np.bincount(m.argmax(1),minlength=5) for m in (sc,sp,sc-sp,su)],np.sum((sc==sc.max(1)[:,None]).sum(1)>1))
print('pair',np.bincount(sc[:,3:].argmax(1)),sum(a[1] for a in q['leak']),max(a[-1] for a in q['leak']))
rows=[]
for n in range(96021,96053):
 with source4(n) as z:t=json.loads(z.read('novel/oracle.json'))
 for a in q['cuts']:
  if a[0]==n and t[a[1]]['kind']!='C':
   rows.append([*list((np.array(a[2:5])-t[a[1]]['role'])**2),*a[5:]])
r=np.array(rows)
for x in (r,r[r[:,3]==1],r[r[:,3]==0]):print(len(x),x.mean(0))
