import experimentXII
from restXII import *
from scoreXI import reduce11
def changes(W,u,l):
 pred=u@W;w=np.argsort(pred,axis=1)
 return w[:,0],np.take_along_axis(pred,w,axis=1)[:,1]-pred.min(1),np.mean((pred-l)**2)
def evidence(n):
 with gzip.open(DX/f'tempo-{n}.gz') as f:temp=json.load(f)
 a=load12('quiet',n);res=[];events=[]
 for i,row in enumerate(a['rows']):
  u,l=map(np.array,(row['u'],row['l']));r=row['runs']['active']
  k0,g0,e0=changes(r['W'][0],u,l)
  k,g,e=changes(r['W'][-1],u,l)
  changed=k0!=k;new=l[np.arange(len(u)),k];old=l[np.arange(len(u)),k0]
  chosen=np.bincount(r['ix'],minlength=len(u))
  m=dict(changes=changed.sum(),reduced=((g<g0)&~changed).sum(),improve=sum(new<old),damage=sum(new>old),historical=e0-e,pastGain=np.mean(old-new),most=chosen.max(),selectedError=np.average(old,weights=chosen)-old.mean())
  ev={}
  for label,h in temp[i].items():
   log=h['log'];js=[j for j in range(1,len(log)) if log[j-1]['index']<0<=log[j]['index']]
   sep=[j for j in js if j>2 and all(log[j-v]['index']<0 for v in range(1,4))]
   ev[label]=dict(gaps=js,longGaps=sep,returnsSame=[j for j in js if log[j]['index'] in [z['index'] for z in log[:j]]])
   m[label+'resume']=int(bool(js));m[label+'delayed']=int(bool(sep));m[label+'same']=int(bool(ev[label]['returnsSame']))
  m['excess']=m['learnedresume']-m['permresume']
  res.append(m);events.append(dict(n=n,branch=i,visits=r['ix'],oldChoice=k0,revisedChoice=k,oldGap=g0,newGap=g,temporal=ev))
 return reduce11(res,np.mean),events
if __name__=='__main__':
 r=[];events=[]
 for n in read('PROTOCOL_XII.json')['parents']:
  d,e=evidence(n);r.append(d);events.extend(e)
 s=reduce11(r,stats);put('EPISODES_XII.json',dict(events=events,rows=r,summary=s))
 print({k:v['mean'] for k,v in s.items()});print(s['excess'])

