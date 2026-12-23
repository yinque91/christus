from verify13 import *
from practice13 import unseen, predictions, advance, world, risk
def resume(n,i,data,mid):
 d=mid['state'];c=copy.deepcopy(data[0].c);h=np.array(mid['h'])
 c.h=h[:200];c.c=h[200:];c.step_index=d['step']
 init=c,np.array(d['W']),np.array(d['trace']),d['query'],None if d['drive'] is None else np.array(d['drive'])
 return roll(data,Port(data),96,'A',0,initial=init)
def replay():
 lock,cfg,parent=startup();count=0;tests=0;late=0
 for n,s in zip(cfg['parents'],cfg['seeds']):
  coreGuard();pop=subject(n,parent);a=load13('rest',n)['logs'];midpoints=load13('mid',n);v=load13('probe',n)
  for i,data in enumerate(pop):
   d=a[i]['A'];r,y=resume(n,i,data,midpoints[i])
   compare(r['events'],d['events'][96:])
   for k in ('W','drive','query','trace','step','faults'):compare(r[k],d[k])
   with np.load(Z13/f'track-{n}-{i}.npz') as h:assert np.array_equal(y.astype('float32'),h['A'][96:]) and np.array_equal(y[-1],h['A_terminal'])
   last={}
   for t,e in enumerate(d['events']):
    if mem(e):
     j=e[1]
     if j in last and last[j]<96<=t and t-last[j]>=32:late+=1
     last[j]=t
   count+=1
   if not d['requests']:assert v[i] is None;continue
   assert v[i]['request']==d['requests'][0]
   p=reload9((Z13/f'rest-{n}-{i}.zip').read_bytes(),parent)
   m,r=data[1:3];r.W=np.array(d['W'])
   compare(unseen(p,m,r,s),v[i]['before'])
   for k in ('own','fixed','assigned','random'):
    q,b,c=copy.deepcopy((p,m,r));x=v[i][k];j=x['action']
    lab,pair=world(s,500,0);o=q.observe(pair);pred,u,z=predictions(q,b,c,o)
    compare(pred,x['pred']);frame=lab.apply(j);compare(frame,x['frame'])
    y=advance(q,o,j,frame,0);compare(y,x['y']);c.update(u,risk(pred[:,j],y));b.update(z,j,y,pred[0],[0,0])
    compare(vars(b),x['predictor']);compare(vars(c),x['router'])
    if k=='own':q=reload9((Z13/f'practice-{n}-{i}.zip').read_bytes(),parent)
    compare(unseen(q,b,c,s),x['after']);tests+=1
 assert not blocked
 return dict(arms=count*len(modes),resumed=count,crossLate=late,practice=tests,llm=len(blocked))
if __name__=='__main__':
 a=replay();print(a);put('RECOVERY_XIII.json',a)

